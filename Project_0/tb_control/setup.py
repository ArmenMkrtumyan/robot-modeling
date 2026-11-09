from setuptools import setup

package_name = 'tb_control'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    entry_points={
        'console_scripts': [
            'scenario_1 = tb_control.scenario_1:main',
            'scenario_2 = tb_control.scenario_2:main',
        ],
    },
)
