# CAD export

`FinalAssembly_export/` is the SolidWorks-to-URDF export of the team's CAD assembly
("FinalAssembly"), as produced by the exporter. It is the input of `Scripts/rectify_urdf.py`,
which builds the robot model used in RViz and Gazebo from it
(`Package/warehouse_robot/urdf/warehouse_robot_core.urdf.xacro`, `config/robot_geometry.yaml` and
the meshes): it puts the frames, joint axes and zero pose in DH-friendly form and corrects the
centre of mass, without moving any part.

The SolidWorks part and assembly files are submitted separately, with the report.
