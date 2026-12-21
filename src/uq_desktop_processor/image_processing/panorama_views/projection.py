"""
Equirectangular-to-rectilinear remapping grids for perspective panorama views.
"""

import numpy as np


def generate_rectilinear_maps(
    eq_width: int,
    eq_height: int,
    crop_size: int,
    fov_deg: float,
    yaw_deg: float,
    pitch_deg: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build OpenCV remap grids that sample a perspective crop from an equirectangular panorama.

    Pixel coordinates of a square pinhole image are converted to unit rays, rotated by
    pitch then yaw, and projected onto longitude/latitude. The resulting ``map_x`` /
    ``map_y`` arrays are in equirectangular pixel space and can be passed to ``cv2.remap``.

    :param eq_width: Width of the source equirectangular image, in pixels.
    :param eq_height: Height of the source equirectangular image, in pixels.
    :param crop_size: Side length of the square output crop, in pixels.
    :param fov_deg: Field of view of the virtual camera, in degrees.
    :param yaw_deg: Horizontal look direction, in degrees.
    :param pitch_deg: Vertical look direction, in degrees. Defaults to 6.0.
    :return: Pair ``(map_x, map_y)`` of ``float32`` arrays shaped ``(crop_size, crop_size)``.

    Example::
        In: generate_rectilinear_maps(4096, 2048, 294, 90.0, 45.0, 6.0)
        Out: two (294, 294) float32 remap grids
    """
    fov_rad = np.radians(fov_deg)
    # Pinhole focal length in pixels for a square crop
    focal_length = 0.5 * crop_size / np.tan(0.5 * fov_rad)

    # Pixel coordinates centered on the crop origin
    u = np.arange(crop_size) - (crop_size - 1) / 2.0
    v = np.arange(crop_size) - (crop_size - 1) / 2.0
    u_grid, v_grid = np.meshgrid(u, v)

    z = np.full_like(u_grid, focal_length, dtype=np.float32)
    x = u_grid.astype(np.float32)
    y = v_grid.astype(np.float32)

    # Unit rays from the virtual camera through each output pixel
    norm = np.sqrt(x**2 + y**2 + z**2)
    x, y, z = x / norm, y / norm, z / norm

    pitch_rad = np.radians(pitch_deg)
    yaw_rad = np.radians(yaw_deg)

    # Pitch then yaw so the crop can look slightly downward along the driving heading
    r_pitch = np.array(
        [
            [1, 0, 0],
            [0, np.cos(pitch_rad), -np.sin(pitch_rad)],
            [0, np.sin(pitch_rad), np.cos(pitch_rad)],
        ]
    )
    r_yaw = np.array(
        [
            [np.cos(yaw_rad), 0, np.sin(yaw_rad)],
            [0, 1, 0],
            [-np.sin(yaw_rad), 0, np.cos(yaw_rad)],
        ]
    )
    r_total = r_yaw @ r_pitch

    rays = np.stack([x.flatten(), y.flatten(), z.flatten()], axis=0)
    rotated_rays = r_total @ rays

    rx = rotated_rays[0].reshape((crop_size, crop_size))
    ry = rotated_rays[1].reshape((crop_size, crop_size))
    rz = rotated_rays[2].reshape((crop_size, crop_size))

    lon = np.arctan2(rx, rz)
    lat = np.arcsin(np.clip(-ry, -1.0, 1.0))

    # Equirectangular mapping: lon wraps around width, lat spans top-to-bottom
    map_x = (lon / (2 * np.pi) + 0.5) * eq_width
    map_y = (-lat / np.pi + 0.5) * eq_height
    return map_x.astype(np.float32), map_y.astype(np.float32)
