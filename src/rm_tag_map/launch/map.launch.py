"""Three-tag detector + map node. Start the robomaster driver first, in its own terminal (ToF on):

    ros2 launch robomaster_ros ep.launch conn_type:=sta video_resolution:=720 chassis_timeout:=0.6 tof_0:=true

One trial (robot on the start marks, facing Tag 1):
    ros2 launch rm_tag_map map.launch.py trial:=1
    ros2 launch rm_tag_map map.launch.py trial:=1 save_frames:=true      # filmed trial: camera frames for the video
Travel calibration drive N7 (no tags or ToF needed, logs to data/calibration/drive_NN; calib_travel.py runs it):
    ros2 launch rm_tag_map map.launch.py trial:=1 calib:=true

The launch ends when the map node finishes. All numbers: config/params.yaml + config/calibration.yaml of the repo
(found through the --symlink-install link, $PHASE5_ROOT, or repo_root:=...).
"""
import os
import time
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def repo_root(hint):
    cands = [Path(os.path.expanduser(hint))] if hint else []
    if os.environ.get('PHASE5_ROOT'):
        cands.append(Path(os.path.expanduser(os.environ['PHASE5_ROOT'])))
    cands += list(Path(os.path.realpath(__file__)).parents)
    cands += [Path.cwd(), *Path.cwd().parents]
    for c in cands:
        if (c / 'config' / 'params.yaml').is_file() and (c / 'kf_tags').is_dir():
            return c.resolve()
    raise RuntimeError('Phase 5 repo not found: pass repo_root:=/path/to/repo or export PHASE5_ROOT=/path/to/repo')


def truthy(text):
    return text.strip().lower() in ('1', 'true', 'yes', 'on')


def setup(context):
    trial = int(LaunchConfiguration('trial').perform(context))
    calib = truthy(LaunchConfiguration('calib').perform(context))
    root = repo_root(LaunchConfiguration('repo_root').perform(context))
    frames = ''
    if truthy(LaunchConfiguration('save_frames').perform(context)) and not calib:
        frames = str(root / 'data' / 'frames' / f'trial_{trial:02d}' / time.strftime('%Y%m%d_%H%M%S'))
    nodes = []
    if not calib:
        nodes.append(Node(package='rm_tag_map', executable='tag_detector', name='tag_detector', output='screen',
                          parameters=[{'repo_root': str(root), 'save_frames_dir': frames}]))
    mapper = Node(package='rm_tag_map', executable='map_node', name='tag_map', output='screen', emulate_tty=True,
                  parameters=[{'trial': trial, 'calib': calib, 'repo_root': str(root)}])
    stop_all = RegisterEventHandler(OnProcessExit(target_action=mapper, on_exit=[EmitEvent(event=Shutdown(
        reason='map node finished'))]))
    return [*nodes, mapper, stop_all]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('trial', default_value='0'),
        DeclareLaunchArgument('calib', default_value='false'),
        DeclareLaunchArgument('save_frames', default_value='false'),
        DeclareLaunchArgument('repo_root', default_value=''),
        OpaqueFunction(function=setup),
    ])
