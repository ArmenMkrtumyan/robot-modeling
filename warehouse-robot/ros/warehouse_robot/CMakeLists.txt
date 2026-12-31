cmake_minimum_required(VERSION 3.8)
project(warehouse_robot)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# Shared Python code (kinematics, mecanum maths) used by the nodes and the analysis scripts.
ament_python_install_package(${PROJECT_NAME})

install(DIRECTORY config launch meshes rviz urdf worlds
  DESTINATION share/${PROJECT_NAME}
)

# Every scripts/<name>.py is installed as the executable <name>.
file(GLOB NODE_SCRIPTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/*.py")
foreach(script ${NODE_SCRIPTS})
  get_filename_component(name ${script} NAME_WE)
  install(PROGRAMS ${script} DESTINATION lib/${PROJECT_NAME} RENAME ${name})
endforeach()

ament_package()
