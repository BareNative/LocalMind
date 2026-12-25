# Turns a SPIR-V or DXIL binary into a comma-separated list of 32-bit words (little endian), for inclusion in C++.
file(READ "${INPUT}" hex HEX)
string(REGEX REPLACE "(..)(..)(..)(..)" "0x\\4\\3\\2\\1,\n" words "${hex}")
file(WRITE "${OUTPUT}" "${words}")
