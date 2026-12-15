"""
FalsifyX Media Storage Management Module.

Provides private, persistent, isolated storage for uploaded images and videos.
Features:
- Opaque UUID-based physical filenames (preventing directory traversal and filename collision).
- User-provided original filenames preserved strictly as metadata.
- Isolated subfolders for 'images' and 'videos' under Config.PRIVATE_MEDIA_FOLDER.
- Strict path-traversal prevention validating all resolved paths against the private media root.
- Atomic file writes via temporary part-files to prevent partial or corrupted retained media.
- Pre-allocation disk space verification.
- Reference-counted garbage collection for user deletions and 50-record retention eviction.
"""

import os
import shutil
import uuid
from typing import Dict, Any, Optional, List
from config import Config

MEDIA_MIME_TYPES = {
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.webp': 'image/webp',
    '.mp4': 'video/mp4',
    '.webm': 'video/webm',
    '.avi': 'video/x-msvideo',
    '.mov': 'video/quicktime',
}


def get_private_media_root() -> str:
    """Return the resolved absolute filesystem path for private media storage."""
    root = getattr(Config, 'PRIVATE_MEDIA_FOLDER', os.path.join(Config.BASE_DIR, 'instance', 'media'))
    os.makedirs(root, exist_ok=True)
    return os.path.abspath(root)


def get_media_subfolder(media_type: str) -> str:
    """Return the designated subfolder name for a media modality ('images' or 'videos')."""
    return 'videos' if str(media_type).lower() == 'video' else 'images'


def get_mime_type(filename_or_ext: str, default: str = 'application/octet-stream') -> str:
    """Detect standard MIME type based on file extension."""
    if not filename_or_ext:
        return default
    s = str(filename_or_ext).strip().lower()
    if s in MEDIA_MIME_TYPES:
        return MEDIA_MIME_TYPES[s]
    dot_idx = s.rfind('.')
    if dot_idx != -1:
        ext = s[dot_idx:]
        if ext in MEDIA_MIME_TYPES:
            return MEDIA_MIME_TYPES[ext]
    elif f".{s}" in MEDIA_MIME_TYPES:
        return MEDIA_MIME_TYPES[f".{s}"]
    return default


def check_disk_space(required_bytes: int, min_free_margin_bytes: int = 50 * 1024 * 1024) -> bool:
    """
    Verify whether the storage volume hosting private media has sufficient free space.
    Requires at least required_bytes + min_free_margin_bytes (default 50 MB safety margin).
    """
    try:
        storage_root = get_private_media_root()
        usage = shutil.disk_usage(storage_root)
        return usage.free >= (required_bytes + min_free_margin_bytes)
    except Exception as e:
        print(f"Warning: Unable to check disk space: {e}")
        # If disk check fails, assume true rather than crashing unless an actual IO error occurs
        return True


def save_persistent_media(source_filepath: str, media_type: str, original_filename: str) -> Dict[str, Any]:
    """
    Securely store an uploaded image or video into the private persistent media repository.

    Steps:
    1. Validate source file exists and is non-empty.
    2. Check storage capacity on target filesystem.
    3. Generate an opaque UUID-based storage filename.
    4. Write atomically via a temporary .part file.
    5. Verify written file integrity (size match).
    6. Return metadata dictionary with relative storage path and MIME type.

    Returns:
        dict: Storage result containing media_id, storage_relpath, media_available, etc.
    """
    if not source_filepath or not os.path.isfile(source_filepath):
        return {
            'success': False,
            'media_available': False,
            'error': 'Source file does not exist on disk.'
        }

    try:
        source_size = os.path.getsize(source_filepath)
        if source_size == 0:
            return {
                'success': False,
                'media_available': False,
                'error': 'Source file is empty (0 bytes).'
            }

        # Check available storage before writing
        if not check_disk_space(source_size):
            return {
                'success': False,
                'media_available': False,
                'error': 'Insufficient disk space in private media storage.'
            }

        subfolder = get_media_subfolder(media_type)
        media_root = get_private_media_root()
        target_dir = os.path.join(media_root, subfolder)
        os.makedirs(target_dir, exist_ok=True)

        # Generate opaque UUID storage filename (never use user-supplied filename in filesystem)
        ext = os.path.splitext(original_filename)[1].lower()
        if not ext:
            ext = os.path.splitext(source_filepath)[1].lower()
        media_id = f"m_{uuid.uuid4().hex}"
        storage_filename = f"{media_id}{ext}"
        storage_relpath = f"{subfolder}/{storage_filename}"
        target_path = os.path.join(target_dir, storage_filename)

        # Atomic copy: write to unique part file first, then replace
        part_path = f"{target_path}.part_{uuid.uuid4().hex[:8]}"
        try:
            shutil.copy2(source_filepath, part_path)
            # Verify copied size
            if os.path.getsize(part_path) != source_size:
                raise IOError(f"Copied size mismatch: expected {source_size}, got {os.path.getsize(part_path)}")
            os.replace(part_path, target_path)
        except Exception as copy_err:
            if os.path.exists(part_path):
                try:
                    os.remove(part_path)
                except Exception:
                    pass
            if os.path.exists(target_path):
                try:
                    os.remove(target_path)
                except Exception:
                    pass
            raise copy_err

        mime_type = get_mime_type(ext)

        return {
            'success': True,
            'media_available': True,
            'media_id': media_id,
            'storage_relpath': storage_relpath,
            'storage_filename': storage_filename,
            'media_type': media_type,
            'original_filename': original_filename,
            'file_size': source_size,
            'mime_type': mime_type
        }

    except Exception as e:
        print(f"Error persisting media file for {original_filename}: {e}")
        return {
            'success': False,
            'media_available': False,
            'error': f"Failed to persist media: {str(e)}"
        }


def resolve_safe_media_path(storage_relpath: str) -> Optional[str]:
    """
    Validate and resolve a relative media storage path against the private media root.
    Strictly prevents directory traversal and rejects paths pointing outside the root.

    Returns:
        Optional[str]: Absolute path if valid and exists on disk, else None.
    """
    if not storage_relpath or not isinstance(storage_relpath, str):
        return None

    try:
        media_root = get_private_media_root()
        # Clean relative path: convert forward/backward slashes and remove leading separators
        clean_rel = storage_relpath.replace('\\', '/').lstrip('/')
        # Reject obvious traversal sequences
        if '..' in clean_rel.split('/'):
            return None

        resolved_path = os.path.abspath(os.path.join(media_root, clean_rel))

        # Enforce that resolved_path is strictly within media_root
        common = os.path.commonpath([media_root, resolved_path])
        if common != media_root:
            return None

        if os.path.isfile(resolved_path):
            return resolved_path

        return None
    except Exception as e:
        print(f"Error resolving media path '{storage_relpath}': {e}")
        return None


def remove_persistent_media_file(storage_relpath: str) -> bool:
    """
    Safely delete a physical media file from private storage.
    Ensures path validity before attempting deletion.
    """
    if not storage_relpath:
        return False

    abs_path = resolve_safe_media_path(storage_relpath)
    if not abs_path:
        return False

    try:
        os.remove(abs_path)
        print(f"Cleaned up persistent media file: {storage_relpath}")
        return True
    except Exception as e:
        print(f"Warning: Failed to remove persistent media file '{storage_relpath}': {e}")
        return False


def cleanup_unreferenced_media(history_data: Dict[str, Any], candidate_records: List[Dict[str, Any]]) -> int:
    """
    Garbage-collect stored media files associated with evicted or deleted records,
    ensuring a file is only removed if NO remaining history record in ANY user account references it.

    Args:
        history_data: Current full user history dictionary containing data['users'].
        candidate_records: List of records being evicted or deleted.

    Returns:
        int: Count of physical files deleted.
    """
    if not candidate_records or not isinstance(history_data, dict):
        return 0

    # Build reference counts across all users currently in history_data
    current_refs = set()
    for user_data in history_data.get('users', {}).values():
        for record in user_data.get('history', []):
            relpath = record.get('storage_relpath')
            if relpath:
                current_refs.add(relpath)

    deleted_count = 0
    checked_candidates = set()
    for candidate in candidate_records:
        relpath = candidate.get('storage_relpath')
        if not relpath or relpath in checked_candidates:
            continue
        checked_candidates.add(relpath)

        # Only delete if no active record in history_data references this storage_relpath
        if relpath not in current_refs:
            if remove_persistent_media_file(relpath):
                deleted_count += 1

    return deleted_count

