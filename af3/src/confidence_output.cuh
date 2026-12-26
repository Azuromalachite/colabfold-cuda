#pragma once
#include "../../cpp/featurise/confidence_mode.h"
#include <cerrno>
#include <cstdio>
#include <string>
#include <sys/stat.h>

// A rerun with fewer outputs must not leave scores from an older structure beside it.
inline bool scoreFileAbsent(const std::string& path) {
  struct stat st;
  if (lstat(path.c_str(), &st) != 0 && errno == ENOENT) return true;
  fprintf(stderr, "--confidence: check %s or use a fresh output prefix\n", path.c_str());
  return false;
}

inline bool freshConfidence(const std::string& stem, bool scored, bool ranked) {
  return scoreFileAbsent(stem + "_confidences.json") &&
         (scored || scoreFileAbsent(stem + "_summary_confidences.json")) &&
         (ranked || scoreFileAbsent(stem + "_ranking_scores.csv"));
}

// The frontend publishes prepared CIFs, confidence JSON and the ranking together.
inline bool stagedOutput(lf::ConfidenceMode mode) {
  return mode == lf::ConfidenceMode::PreparedSummary || mode == lf::ConfidenceMode::PreparedNone;
}

inline std::string nativePath(lf::ConfidenceMode mode, const std::string& dir, const std::string& path) {
  if (path == "/dev/null" || !stagedOutput(mode)) return path;
  return dir + "/confidence/" + path.substr(path.rfind('/') + 1);
}
