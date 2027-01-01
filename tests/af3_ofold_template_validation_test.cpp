// python3 tests/test_af3_ofold_template_validation.py
// (ofold.cuh needs a GPU to include, so the driver cuts the functions under test out of af3/src into
// af3_ofold_template_extract.inc, then: c++ -std=c++17 -O2 -fsanitize=address,undefined -I<build> -I. <this file>)
//
// Regression test for OFold's two per-job template files as cf-af3 --serve reads them:
//   confidence.template.json  ofo::ofoldOutputs (ofold.cuh) and ofo::graph80::ofoldOutputsFromContact (ofold_graph80.cuh)
//   pdb.template              ofo::loadOfoldPdbTemplate and ofo::writeOfoldPdb (ofold.cuh)
// A malformed one must end the JOB (lfFailJob's JobFailure, with a sentence naming the file), never the SERVER:
// not lfExit's _exit, not a signal, and not a fold that goes on with fields it read past the end of a row or
// coordinates it read past the end of the sample.
//
// Every case runs in a forked child set up as serveJobs sets up a job (lfdone::path is its .done), so "the server
// died" is observed and not inferred: the child's exit status is the server's.
#include <sys/wait.h>
#include <unistd.h>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cpp/structure.h"
#include "cpp/featurise/json.h"                // (lf::parseJson: ofold.cuh includes it for the confidence template's check)
#include "cpp/featurise/ptm.h"
#define LF_TLS                                   // (common.cuh's default: one fold a process)
#include "af3/src/pdb_template_index.h"
#include "af3_ofold_template_extract.inc"

namespace fs = std::filesystem;

namespace {

int checks = 0, failures = 0;
// Counted and reported under NDEBUG too; main() ends with std::exit(1) if any failed.
void check(bool ok, const std::string& what, const std::string& got = "") {
  ++checks;
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "FAIL: %s%s%s\n", what.c_str(), got.empty() ? "" : "\n      got: ", got.c_str());
}

void writeFile(const fs::path& p, const std::string& text) {
  std::ofstream out(p, std::ios::binary);
  out << text;
  out.close();
  if (!out) { std::fprintf(stderr, "cannot write %s\n", p.c_str()); std::exit(1); }
}
std::string readFile(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// ---------------------------------------------------------------- what became of the server

enum class End { Returned, JobFailed, OtherException, WrongResult, ServerExit, ServerSignal };
struct Outcome {
  End end;
  int detail = 0;            // the exit code, or the signal
  std::string message;       // the JobFailure's sentence
  bool done = false;         // lfExit wrote the job's .done on its way out
  std::string text() const {
    switch (end) {
      case End::Returned: return "the fold went on (no failure reported)";
      case End::JobFailed: return "JobFailure \"" + message + "\"";
      case End::OtherException: return "an exception that is not a JobFailure: " + message;
      case End::WrongResult: return "returned, with a wrong result: " + message;
      case End::ServerExit:
        return "THE SERVER EXITED, _exit(" + std::to_string(detail) + ")" + (done ? " by lfExit (it wrote the .done first)" : "");
      case End::ServerSignal: return "THE SERVER DIED on signal " + std::to_string(detail) + " (" + strsignal(detail) + ")";
    }
    return "?";
  }
};

// Run `job` as serveJobs' runFold runs a fold: in a child, with lfdone::path set, and with its catch clauses.
// `job` returns "" or what is wrong with a result it expected.
Outcome serve(const fs::path& dir, const std::function<std::string()>& job) {
  const fs::path done = dir / "job.done", said = dir / "job.said", log = dir / "job.log";
  fs::remove(done); fs::remove(said);
  std::fflush(stdout); std::fflush(stderr);
  const pid_t pid = fork();
  if (pid < 0) { std::perror("fork"); std::exit(1); }
  if (pid == 0) {
    if (!std::freopen(log.c_str(), "w", stderr)) _exit(97);      // (a sanitizer's report on the stock tree: kept, not shown)
    alarm(60);                                                    // (a parser that never ends is a dead server too)
    lfdone::path = done.string();
    int code = 0;
    std::string message;
    try { message = job(); if (!message.empty()) code = 44; }
    catch (const JobFailure& e) { message = e.what(); code = 42; }
    catch (const std::exception& e) { message = e.what(); code = 43; }
    writeFile(said, message);
    _exit(code);
  }
  int status = 0;
  while (waitpid(pid, &status, 0) < 0) if (errno != EINTR) { std::perror("waitpid"); std::exit(1); }
  Outcome o{End::ServerSignal};
  o.done = fs::exists(done);
  if (WIFSIGNALED(status)) { o.detail = WTERMSIG(status); return o; }
  o.detail = WEXITSTATUS(status);
  o.message = fs::exists(said) ? readFile(said) : "";
  o.end = o.detail == 0 ? End::Returned : o.detail == 42 ? End::JobFailed : o.detail == 43 ? End::OtherException
        : o.detail == 44 ? End::WrongResult : End::ServerExit;
  return o;
}

void expectJobFails(const std::string& what, const Outcome& o, const char* file) {
  check(o.end == End::JobFailed && o.message.find(file) != std::string::npos,
        what + ": must fail the job with a JobFailure naming " + file, o.text());
}
void expectFolds(const std::string& what, const Outcome& o) { check(o.end == End::Returned, what + ": must fold", o.text()); }

// ---------------------------------------------------------------- the job: three tokens, three atoms

constexpr int T = 3, A = 3;

ofo::Host host() {
  ofo::Host h{};
  h.T = T; h.A = A; h.FT = ofo::NTOK;
  h.tokFeat.assign((size_t)T * h.FT, 0.f);
  for (int t = 0; t < T; ++t) h.tokFeat[(size_t)t * h.FT + 6 + t] = 1.f;      // (three protein residues)
  h.tokMask.assign(T, 1); h.rep = {0, 1, 2}; h.refMask.assign(A, 1);
  h.chain.assign(T, 0); h.resIdx = {0, 1, 2};
  h.pos = {0, 0, 0, 3.8f, 0, 0, 7.6f, 0, 0};
  return h;
}

// cpp/featurise/ofold_features.h's row: [slot, chain, residue, component, atom, element, molecule, hetero]
const char* const ROW[A] = {"[0,\"A\",1,\"ALA\",\"CA\",\"C\",1,0]", "[1,\"A\",2,\"GLY\",\"CA\",\"C\",1,0]",
                            "[2,\"A\",3,\"SER\",\"OG\",\"O\",1,1]"};
std::string confidence(const std::string& row0, const std::string& row1, const std::string& row2) {
  return "{\"tokens\":[0,1,2],\"token_chain_ids\":[\"A\",\"A\",\"A\"],\"token_res_ids\":[1,2,3],\"atoms\":[" + row0 + "," +
         row1 + "," + row2 + "],\"bonds\":[]}";
}

std::string wrongAtoms(const ofo::OfoldOut& o) {
  if (o.atoms.size() != (size_t)A) return "atoms.size() " + std::to_string(o.atoms.size());
  const auto& a = o.atoms[1];
  if (a.slot != 1 || a.chain != "A" || a.seq != 2 || a.res != "GLY" || a.comp != "GLY" || a.name != "CA" || a.element != "C" ||
      a.molecule != 1 || a.het) return "row 1 was not read as written";
  const auto& b = o.atoms[2];
  if (b.slot != 2 || b.seq != 3 || b.res != "SER" || b.name != "OG" || b.element != "O" || !b.het) return "row 2 was not read as written";
  if (o.contact.size() != (size_t)T * T || o.frame.size() != (size_t)T) return "contact or frame has the wrong size";
  return "";
}

// Both readers of confidence.template.json: the ungraphed path's and graph80's.
struct Reader { const char* name; std::function<std::string(const std::string& dir)> read; };
const Reader READERS[] = {
  {"ofoldOutputs", [](const std::string& dir) {
     return wrongAtoms(ofo::ofoldOutputs(host(), dir, std::vector<float>((size_t)T * T * 4, 0.f))); }},
  {"graph80::ofoldOutputsFromContact", [](const std::string& dir) {
     return wrongAtoms(ofo::graph80::ofoldOutputsFromContact(host(), dir, std::vector<float>((size_t)T * T, 0.5f))); }},
};

// ---------------------------------------------------------------- pdb.template

// An atom record as the featuriser writes it: the atom's index where its coordinates go (x = index / 1000,
// y = index % 1000), each in eight columns from column 30.
std::string record(int serial, const std::string& x, const std::string& y) {
  char head[40];
  std::snprintf(head, sizeof head, "ATOM  %5d  CA  ALA A%4d    ", serial, serial);
  return std::string(head) + x + y + "   0.000  1.00  0.00           C\n";
}
std::string index8(int v) { char b[16]; std::snprintf(b, sizeof b, "%8.3f", (double)v); return b; }
std::string record(int serial, int atom) { return record(serial, index8(atom / 1000), index8(atom % 1000)); }
std::string filled(int serial, const std::vector<float>& x, const std::vector<float>& plddt, int atom) {
  char head[40], body[80];
  std::snprintf(head, sizeof head, "ATOM  %5d  CA  ALA A%4d    ", serial, serial);
  std::snprintf(body, sizeof body, "%8.3f%8.3f%8.3f%6.2f%6.2f", x[atom * 3], x[atom * 3 + 1], x[atom * 3 + 2], 1.0, plddt[atom]);
  return std::string(head) + body + "           C\n";
}
std::vector<float> coordinates(int atoms) {
  std::vector<float> x((size_t)atoms * 3);
  for (size_t i = 0; i < x.size(); ++i) x[i] = (float)(0.125 * (double)i - 7.0);
  return x;
}
std::vector<float> confidences(int atoms) {
  std::vector<float> p(atoms);
  for (int a = 0; a < atoms; ++a) p[a] = (float)(30 + a % 60) + 0.25f;
  return p;
}

// Both ways a sample is written: reading the template for the one file, and from OfoldWriter's cached template.
struct Writer { const char* name; bool cached; };
const Writer WRITERS[] = {{"writeOfoldPdb", false}, {"loadOfoldPdbTemplate + writeOfoldPdb(cached)", true}};
std::string writePdb(const Writer& w, const fs::path& dir, int atoms, const std::string& want) {
  const std::string tmpl = (dir / "pdb.template").string(), out = (dir / "out.pdb").string();
  const std::vector<float> x = coordinates(atoms), plddt = confidences(atoms);
  fs::remove(out);
  if (w.cached) {
    const ofo::OfoldPdbTemplate t = ofo::loadOfoldPdbTemplate(tmpl);
    ofo::writeOfoldPdb(tmpl, out, x.data(), plddt, &t);
  } else {
    ofo::writeOfoldPdb(tmpl, out, x.data(), plddt);
  }
  return want.empty() || readFile(out) == want ? "" : "out.pdb is not the template with each atom's coordinates";
}

}  // namespace

int main() {
  std::string made = (fs::temp_directory_path() / "af3_ofold_template_validation_XXXXXX").string();
  std::vector<char> buf(made.begin(), made.end()); buf.push_back(0);
  if (!mkdtemp(buf.data())) { std::perror("mkdtemp"); return 1; }
  const fs::path dir = buf.data();
  const fs::path json = dir / "confidence.template.json", pdb = dir / "pdb.template";

  // 0. The harness tells a dead server from a failed job: lfExit is the real one and is seen as the server's end
  // (with its .done written), a JobFailure as the job's, a fault as a signal.
  {
    const Outcome exited = serve(dir, []() -> std::string { std::fprintf(stderr, "fatal\n"); lfExit(1); });
    check(exited.end == End::ServerExit && exited.detail == 1 && exited.done, "harness: lfExit(1) is the server's end", exited.text());
    const Outcome failed = serve(dir, []() -> std::string { lfFailJob("the job, by name"); });
    check(failed.end == End::JobFailed && failed.message == "the job, by name" && !failed.done, "harness: lfFailJob is the job's end", failed.text());
    const Outcome faulted = serve(dir, []() -> std::string { raise(SIGSEGV); return ""; });      // (SIGABRT under ASan)
    // (a signal, or the sanitizer's own exit: g++'s libasan leaves with _exit(1), without a .done)
    check((faulted.end == End::ServerSignal || faulted.end == End::ServerExit) && !faulted.done, "harness: a fault is the server's end", faulted.text());
  }

  for (const Reader& r : READERS) {
    const std::string on = std::string(r.name) + ", confidence.template.json ";
    auto read = [&](const std::string& text) {
      writeFile(json, text);
      return serve(dir, [&] { return r.read(dir.string()); });
    };

    // 1. Controls, which hold before the hardening too: the featuriser's file folds, and the two refusals the readers
    // already make are a JobFailure.
    expectFolds(on + "as the featuriser writes it", read(confidence(ROW[0], ROW[1], ROW[2])));
    fs::remove(json);
    expectJobFails(on + "missing", serve(dir, [&] { return r.read(dir.string()); }), "confidence.template.json");
    expectJobFails(on + "with two atom rows for three atoms",
                   read("{\"tokens\":[0,1,2],\"token_chain_ids\":[\"A\",\"A\",\"A\"],\"token_res_ids\":[1,2,3],\"atoms\":[" +
                        std::string(ROW[0]) + "," + ROW[1] + "]}"),
                   "confidence.template.json");

    // 2. Site A, the parse: a file cut short (a featuriser killed mid-write, a partial copy) reached Json::value's lfExit(1).
    const std::pair<const char*, std::string> cut[] = {
      {"empty", ""},
      {"of whitespace only", " \n\t \n"},
      {"cut after a key ({\"tokens\":)", "{\"tokens\":"},
      {"cut inside an array", "{\"tokens\":[0,1,"},
      {"cut inside a key", "{\"tok"},
      {"cut inside the atom rows", confidence(ROW[0], ROW[1], ROW[2]).substr(0, 96)},
    };
    for (const auto& [what, text] : cut) expectJobFails(on + what, read(text), "confidence.template.json");

    // 3. Site B, the atom rows: the right NUMBER of rows (so the count check passes) with one bad row among them.
    const std::pair<const char*, std::string> rows[] = {
      {"a row that is a number", "7"},
      {"a row that is empty", "[]"},
      {"a row of two fields", "[1,\"A\"]"},
      {"a row of seven fields", "[1,\"A\",2,\"GLY\",\"CA\",\"C\",1]"},
      {"a slot that is a string", "[\"1\",\"A\",2,\"GLY\",\"CA\",\"C\",1,0]"},
      {"a chain that is a number", "[1,7,2,\"GLY\",\"CA\",\"C\",1,0]"},
      {"a residue number that is a string", "[1,\"A\",\"2\",\"GLY\",\"CA\",\"C\",1,0]"},
      {"an element that is a number", "[1,\"A\",2,\"GLY\",\"CA\",6,1,0]"},
      {"a slot equal to the atom count", "[3,\"A\",2,\"GLY\",\"CA\",\"C\",1,0]"},
      {"a slot far past the atoms", "[1000000000,\"A\",2,\"GLY\",\"CA\",\"C\",1,0]"},
      {"a negative slot", "[-1,\"A\",2,\"GLY\",\"CA\",\"C\",1,0]"},
      {"a fractional slot", "[1.5,\"A\",2,\"GLY\",\"CA\",\"C\",1,0]"},
    };
    for (const auto& [what, row] : rows) expectJobFails(on + "with " + what, read(confidence(ROW[0], row, ROW[2])), "confidence.template.json");
  }

  for (const Writer& w : WRITERS) {
    const std::string on = std::string(w.name) + ", pdb.template ";
    auto write = [&](const std::string& text, int atoms, const std::string& want = "") {
      writeFile(pdb, text);
      return serve(dir, [&] { return writePdb(w, dir, atoms, want); });
    };

    // 4. Controls: the featuriser's template is written out with each atom's coordinates and nothing else changed, an
    // index past 999 is read from both columns, and a missing template is already a JobFailure.
    {
      const std::vector<float> x = coordinates(A), p = confidences(A);
      const std::string link = "LINK         SG  CYS A   1                 SG  CYS A   3\n";
      expectFolds(on + "as the featuriser writes it",
                  write(link + record(1, 0) + record(2, 1) + record(3, 2) + "TER\nEND\n", A,
                        link + filled(1, x, p, 0) + filled(2, x, p, 1) + filled(3, x, p, 2) + "TER\nEND\n"));
      const int big = 1002;
      const std::vector<float> bx = coordinates(big), bp = confidences(big);
      expectFolds(on + "with atom 1001 of 1002 (x = 1, y = 1)",
                  write(record(1, 0) + record(2, 1001) + "END\n", big, filled(1, bx, bp, 0) + filled(2, bx, bp, 1001) + "END\n"));
      expectFolds(on + "with decimal exponent and padding",
                  write(record(1, "    0e+0", "  +1e0  ") + "END\n", A, filled(1, x, p, 1) + "END\n"));
      expectJobFails(on + "with low field equal to 1000",
                     write(record(1, "   0.000", "1000.000"), big), "pdb.template");
      fs::remove(pdb);
      expectJobFails(on + "missing", serve(dir, [&] { return writePdb(w, dir, A, ""); }), "pdb.template");
    }

    // 5. Site C, the atom index: it was used unchecked to index the sample's coordinates and pLDDT, so a bad one is a
    // fault (far out of range, negative) or, one past the end and for text atof reads as 0, another atom's or no atom's
    // coordinates written as this one's without a word.
    const std::pair<const char*, std::string> index[] = {
      {"a negative index (x = -1)", record(2, "  -1.000", "   0.000")},
      {"a negative index (y = -1)", record(2, "   0.000", "  -1.000")},
      {"an index far past the atoms (9999999)", record(2, "9999.000", " 999.000")},
      {"an index equal to the atom count", record(2, 3)},
      {"an index past the atom count by a thousand's place (x = 1)", record(2, "   1.000", "   0.000")},
      {"index columns that are not numbers", record(2, "     abc", "     xyz")},
      {"index columns that are blank", record(2, "        ", "        ")},
      {"an index column with a number and then text", record(2, "   0.0x0", "   1.000")},
      // Each would select an in-range atom if parsed with strtod and rounded.
      {"a hexadecimal high field", record(2, "    +0X0", "   1.000")},
      {"a hexadecimal low field", record(2, "   0.000", "   0x1p0")},
      {"a fractional low field", record(2, "   0.000", "   1.125")},
      {"a low field cut short by NUL", record(2, "   0.000", std::string("1\0abcdef", 8))},
      {"a negative low field borrowing from x", record(2, "   1.000", "-999.000")},
      {"a high field below double range", record(2, "  1e-400", "   1.000")},
      {"an index that is nan", record(2, "     nan", "   1.000")},
      {"an index that is inf", record(2, "     inf", "   1.000")},
    };
    for (const auto& [what, bad] : index)
      expectJobFails(on + "with " + what, write(record(1, 0) + bad + record(3, 2) + "TER\nEND\n", A), "pdb.template");
  }

  std::error_code ec;
  fs::remove_all(dir, ec);
  if (failures) {
    std::fprintf(stderr, "af3_ofold_template_validation_test: %d of %d checks FAILED\n", failures, checks);
    std::exit(1);
  }
  std::printf("af3_ofold_template_validation_test: ok (%d checks)\n", checks);
  return 0;
}
