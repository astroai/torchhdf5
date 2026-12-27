/* Ends a program in the middle of its writes to files, for tests/edits.py. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <sys/types.h>
#include <unistd.h>

static _Atomic long left = -1, seen = 0;

/* The write with this number is the last one, and with -1 there is none. */
void stop_at(long number) {
    left = number;
    seen = 0;
}

long writes(void) { return seen; }

static int is_last(void) {
    seen++;
    return left >= 0 && atomic_fetch_sub(&left, 1) == 0;
}

ssize_t pwrite64(int file, const void *bytes, size_t len, off64_t at) {
    static __typeof__(&pwrite64) next;
    if (!next)
        next = dlsym(RTLD_NEXT, "pwrite64");
    if (is_last()) {
        /* The system ends a program only between two pages of memory. Of a small write that crosses a border, both parts
         * are there: a few old headers can only change that way. */
        off64_t cut = (at + len / 2) & ~4095L;
        if (cut <= at)
            cut = (at | 4095) + 1;
        if (len > 64 && cut < (off64_t)(at + len) && next(file, bytes, cut - at, at) < 0)
            _exit(1);
        _exit(9);
    }
    return next(file, bytes, len, at);
}

int ftruncate64(int file, off64_t len) {
    static __typeof__(&ftruncate64) next;
    if (!next)
        next = dlsym(RTLD_NEXT, "ftruncate64");
    if (is_last())
        _exit(9);
    return next(file, len);
}
