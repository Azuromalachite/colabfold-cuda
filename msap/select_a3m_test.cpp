// Offline ASan/UBSan regression for msap::readA3m ColabFold cardinalities, multi-# headers, and sequence whitespace.
// c++ -std=c++17 -O1 -g -fsanitize=address,undefined msap/select_a3m_test.cpp -o /tmp/select_a3m_test && /tmp/select_a3m_test
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

static void lfExit(int code) { std::exit(code); }
#include "src/select.cuh"

static std::string writeTemp(const std::string& content) {
  char path[] = "/tmp/msap-select-test-XXXXXX.a3m";
  int fd = mkstemps(path, 4);
  assert(fd >= 0);
  close(fd);
  std::ofstream(path) << content;
  return path;
}

int main() {
  // 1. Homomer cardinality "#5\t2" must produce chain break at 5.
  {
    auto p = writeTemp("#5\t2\n>q\nACDEFACDEF\n");
    auto a = readA3m(p);
    std::remove(p.c_str());
    assert(a.rows.size() == 1 && a.rows[0] == "ACDEFACDEF");
    assert((a.chainBreaks == std::vector<int>{5}));
  }

  // 2. Multi-copy heteromer "#4,3\t2,1" must produce chain breaks at {4, 8}.
  {
    auto p = writeTemp("#4,3\t2,1\n>q\nACDEACDEFGH\n");
    auto a = readA3m(p);
    std::remove(p.c_str());
    assert((a.chainBreaks == std::vector<int>{4, 8}));
  }

  // 3. Multiple '#' header lines before '>' must not accumulate duplicate breaks.
  {
    auto p = writeTemp("#3,4\t1,1\n#3,4\t1,1\n>q\nACDFGHK\n");
    auto a = readA3m(p);
    std::remove(p.c_str());
    assert((a.chainBreaks == std::vector<int>{3}));
  }

  // 4. ASCII whitespace in sequence lines must be stripped instead of becoming 'X' or length errors.
  {
    auto p = writeTemp(">q\nACDE \t \n>h1\nA C D E\t\n");
    auto a = readA3m(p);
    std::remove(p.c_str());
    assert(a.rows.size() == 2);
    assert(a.rows[0] == "ACDE");
    assert(a.rows[1] == "ACDE");
  }

  std::cout << "msap readA3m ColabFold cardinality and whitespace tests passed\n";
  return 0;
}
