# Writes text files, one after the other, as raw string literals that C++ joins: `const char text[] = \n#include "<output>"\n;`.
# INPUTS: the files, separated by '|'.
string(REPLACE "|" ";" inputs "${INPUTS}")
file(WRITE "${OUTPUT}" "")
foreach(input IN LISTS inputs)
    file(READ "${input}" text)
    file(APPEND "${OUTPUT}" "R\"localmind(${text})localmind\"\n")
endforeach()
