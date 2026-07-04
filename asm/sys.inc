%define SYS_READ 0
%define SYS_WRITE 1
%define SYS_OPEN 2
%define SYS_CLOSE 3
%define SYS_LSEEK 8
%define SYS_MMAP 9
%define SYS_MUNMAP 11
%define SYS_PREAD64 17
%define SYS_PWRITE64 18
%define SYS_FTRUNCATE 77
%define SYS_CLOCK_GETTIME 228
%define SYS_EXIT 231

%define STDIN 0
%define STDOUT 1
%define STDERR 2

%define CLOCK_MONOTONIC 1

%define SEEK_SET 0
%define SEEK_CUR 1
%define SEEK_END 2

%define O_RDONLY 0
%define O_WRONLY 1
%define O_CREAT 64
%define O_TRUNC 512
%define PROT_READ 1
%define PROT_WRITE 2
%define MAP_PRIVATE 2
%define MAP_ANONYMOUS 32
