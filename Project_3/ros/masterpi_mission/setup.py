from glob import glob

from setuptools import setup

package_name = "masterpi_mission"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/urdf", glob("urdf/*.urdf")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Armen Mkrtumyan",
    description="Sensors, colour detector and room mission for the real MasterPi",
    license="MIT",
    entry_points={
        "console_scripts": [
            "sonar = masterpi_mission.sonar_node:main",
            "wrist_camera = masterpi_mission.wrist_camera_node:main",
            "cube_detector = masterpi_mission.detector_node:main",
            "room_mission = masterpi_mission.room_mission:main",
            "dashboard = masterpi_mission.dashboard_node:main",
        ],
    },
)
