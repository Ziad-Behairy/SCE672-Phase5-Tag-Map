from glob import glob

from setuptools import setup

package_name = 'rm_tag_map'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Ziad Aboelkhir',
    maintainer_email='117794159+Ziad-Behairy@users.noreply.github.com',
    description='Map three collinear AprilTags from one ToF range, one odometry drive and relative bearings '
                '(SCE 672 Phase 5).',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'tag_detector = rm_tag_map.tag_detector:main',
            'map_node = rm_tag_map.map_node:main',
        ],
    },
)
