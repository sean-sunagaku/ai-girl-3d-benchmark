"""Remove local path metadata from a publication copy without resaving Blender data."""
import hashlib
from pathlib import Path
import struct
import subprocess
import zlib


def sha(data):
    return hashlib.sha256(data).hexdigest()


def chunks(data):
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    i = 8
    while i < len(data):
        n, kind = struct.unpack_from('>I4s', data, i)
        end = i + n + 12
        assert end <= len(data)
        assert zlib.crc32(data[i+4:end-4]) == struct.unpack_from('>I', data, end-4)[0]
        yield kind, data[i+8:end-4], data[i:end]
        i = end
    assert kind == b'IEND'


def png_info(path):
    data = path.read_bytes()
    width, height = struct.unpack_from('>II', data, 16)
    image = b''.join(part for k, part, _ in chunks(data) if k == b'IDAT')
    return dict(width=width, height=height, sha256=sha(data), idat_sha256=sha(image),
                filtered_scanlines_sha256=sha(zlib.decompress(image)))


def public_png(source, dest):
    data = source.read_bytes()
    kept = [data[:8]]
    removed = []
    for kind, value, raw in chunks(data):
        if kind == b'tEXt' and value.startswith(b'File\0') and value[5:6] == b'/':
            removed.append('File')
        else:
            kept.append(raw)
    with dest.open('xb') as f:
        f.write(b''.join(kept))
    assert png_info(source)['idat_sha256'] == png_info(dest)['idat_sha256']
    return removed


def decompress(data):
    return subprocess.run(['zstd', '-qdc'], input=data, stdout=subprocess.PIPE, check=True).stdout


def public_blend(source, dest):
    # Blender's seekable Zstandard stream has an index with 8-byte size pairs.
    # Replace only NUL-terminated home and packed texture path metadata.
    # Retain unmodified frames byte-for-byte, including the original Blender header.
    data = source.read_bytes()
    n, descriptor, magic = struct.unpack('<IBI', data[-9:])
    if descriptor or magic != 0x8F92EAB1:
        raise ValueError('Expected the Blender 5.1 seekable Zstandard format')
    index = len(data) - 17 - 8*n
    assert struct.unpack_from('<II', data, index) == (0x184D2A5E, n*8+9)
    raw = decompress(data)
    home = str(Path.home()).encode() + b'\0'
    assert raw.startswith(b'BLENDER') and raw.count(home) <= 1
    # Keep all binary offsets intact.
    safe = raw.replace(home, b'//'.ljust(len(home), b'\0'))
    # Packed images may store the original full file paths. Keep the
    # packed bytes and replace the known workspace prefix by Blender's //.
    texture_paths = 0
    for path in (source.parent / 'textures').glob('*.png'):
        full = str(path.resolve()).encode() + b'\0'
        relative = ('//textures/' + path.name).encode() + b'\0'
        assert len(relative) <= len(full)
        texture_paths += safe.count(full)
        safe = safe.replace(full, relative.ljust(len(full), b'\0'))
    assert str(Path.home()).encode() not in safe and b'/Users/' not in safe
    assert len(raw) == len(safe)
    frames, sizes = [], []
    i = j = 0
    for csize, usize in struct.iter_unpack('<II', data[index+8:-9]):
        frame = data[i:i+csize]
        chunk = safe[j:j+usize]
        if chunk != raw[j:j+usize]:
            frame = subprocess.run(['zstd', '-q', '-3', '-c', '--stream-size='+str(usize)],
                                   input=chunk, stdout=subprocess.PIPE, check=True).stdout
        frames.append(frame)
        sizes.append(struct.pack('<II', len(frame), usize))
        i += csize
        j += usize
    assert i == index and j == len(raw)
    public = b''.join(frames) + data[index:index+8] + b''.join(sizes) + data[-9:]
    assert decompress(public) == safe
    with dest.open('xb') as f:
        f.write(public)
    return dict(original_sha256=sha(data), sha256=sha(public), identical_to_workspace=data == public,
                bytes=len(public), home_metadata_replaced=raw.count(home), texture_paths_replaced=texture_paths,
                other_uncompressed_bytes_unchanged=True)
