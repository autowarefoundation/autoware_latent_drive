#include "logger.hpp"

#include <stdio.h>
#include <stdlib.h>

namespace logger {

Level Logger::g_k_level = Level::kINFO;

void Logger::LogInfo(Level level, const char *format, ...) {
  if (level > g_k_level) return;

  char    msg[MAXLOGSIZE];
  va_list args;
  va_start(args, format);
  vsnprintf(msg, sizeof(msg), format, args);
  va_end(args);

  switch (level) {
    case Level::kFATAL:
      fprintf(stderr, RED "[fatal]" CLEAR " %s\n", msg);
      exit(1);
    case Level::kERROR:
      fprintf(stderr, RED "[error]" CLEAR " %s\n", msg);
      break;
    case Level::kWARN:
      fprintf(stderr, YELLOW "[warn]" CLEAR " %s\n", msg);
      break;
    case Level::kINFO:
      fprintf(stdout, GREEN "[info]" CLEAR " %s\n", msg);
      break;
    case Level::kVERB:
      fprintf(stdout, PURPLE "[verb]" CLEAR " %s\n", msg);
      break;
    case Level::kDEBUG:
      fprintf(stdout, DGREEN "[debug]" CLEAR " %s\n", msg);
      break;
  }
}

void SetLogLevel(Level level) {
  Logger::g_k_level = level;
}

};  // namespace logger
