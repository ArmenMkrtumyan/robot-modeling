from glob import glob

from setuptools import setup

package_name = "masterpi_driver"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name, package_name + ".hiwonder_official"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Armen Mkrtumyan",
    description="Hiwonder MasterPi hardware driver for the Project 2 warehouse robot",
    license="MIT",
    entry_points={
        "console_scripts": [
            "masterpi_hw = masterpi_driver.hw_node:main",
        ],
    },
)
