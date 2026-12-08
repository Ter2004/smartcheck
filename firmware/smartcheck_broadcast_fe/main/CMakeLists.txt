# The Arduino sketch is the only source; this folder just builds it with ESP-IDF.
set(SKETCH_DIR "${CMAKE_CURRENT_LIST_DIR}/../../smartcheck_broadcast")
idf_component_register(SRCS "main.cpp"
                       INCLUDE_DIRS "${SKETCH_DIR}")
