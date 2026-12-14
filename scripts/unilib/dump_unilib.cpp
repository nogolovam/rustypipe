// Dump the Unicode data of UniLib (as compiled into UDPipe 1) for every code point,
// so that src/tokenizer/unilib_tables.rs replicates it exactly (see gen_unilib_tables.py).
//
// Build (in the UDPipe 1 source tree, src/ directory):
//   g++ -O2 -std=c++11 -I. dump_unilib.cpp unilib/unicode.cpp unilib/uninorms.cpp unilib/utf8.cpp -o dump_unilib
// Output: binary records of 4 little-endian uint32 per code point 0..0x10FFFF:
//   category bit index, lowercase, uppercase, first code point of the NFKD decomposition.

#include <cstdio>
#include <string>

#include "unilib/unicode.h"
#include "unilib/uninorms.h"

using namespace ufal::udpipe::unilib;

int main() {
  std::u32string decomposition;
  for (char32_t chr = 0; chr < 0x110000; chr++) {
    unicode::category_t category = unicode::category(chr);
    uint32_t index = 0;
    while (index < 32 && !(category & (1u << index))) index++;
    decomposition.assign(1, chr);
    uninorms::nfkd(decomposition);
    uint32_t record[4] = {index, uint32_t(unicode::lowercase(chr)), uint32_t(unicode::uppercase(chr)),
                          uint32_t(decomposition.empty() ? 0 : decomposition[0])};
    fwrite(record, sizeof(record), 1, stdout);
  }
  return 0;
}
