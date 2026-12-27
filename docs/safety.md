# Safety

What you can rely on, and what you cannot.

## Numbers

- A number never changes silently. If one does not fit the type that you ask for, that is an error. Only floats are
  rounded, when you ask for smaller ones.
- An answer never has numbers that nobody wrote, unless the format says so: an element that nobody has written has the
  fill value of its dataset.
- With 1 or 64 threads, an answer is the same.

## Damaged and malicious files

A file from somebody else can be damaged, or made to do harm. torchhdf5 is written in Rust, and the few functions that
work with plain pointers say why they are right. A damaged file gives an error: no crash, no memory that belongs to
something else, and not gigabytes of memory for a file of a few bytes. Damage that no checksum covers, such as another
bit in a plain number, cannot be seen by anybody. Write with `checksum=True` if that matters.

There is no code in what `h5.save` writes, and `h5.load` runs none.

Plugins for the HDF5 library are written in C, and what they do with damaged data is up to them. torchhdf5 only loads them if
a program asks for it: with `import hdf5plugin`, with `h5.load_filters`, or with the variable `HDF5_PLUGIN_PATH`.

A file can lead to other files. By default, those are only files in its own folder, see [Links](reading.md#links).

This is tested with a fuzzer, with many thousands of files that were damaged on purpose, and with the damaged files that
made other libraries crash.

## Files that change

Another program may write to a file while you read it. Everything that one call returns belongs to one version of the
file: the names in a group, the attributes, the numbers and texts of a dataset, and all that `load` brings. For that,
torchhdf5 looks at the times of the file after each call. If somebody has written to it meanwhile, it reads everything
again, until nobody writes, or until the same comes out for a while. If a program writes over the file without any
pause, there is an error after two seconds.

A file that only grows can be read all the time, and each call can end at a different row then. `while_written=True` is
for files that a program with the HDF5 library is still writing (SWMR).

What is open sees the new numbers. A dataset keeps the shape that it had when it was opened, and `dataset.refresh()`
gives it the new one. Its name counts: if a program puts another dataset in its place, that one is read, and it is an
error if this has other numbers or fewer rows.

Some changes cannot be seen from here. h5py and others write a file in many steps, and between two of them it can be
incomplete for a moment. And the times say nothing if a program writes over old bytes through mapped memory or with
`O_DIRECT`. It is best to write a new file and give it its name when it is complete, as `h5.save` and `h5.Writer` do.

Long plain arrays that are in memory already are copied from where the system shows the file, which is quicker than to
read them. If the file is cut off at this moment, the system sends the signal SIGBUS. So the first such read puts a
handler for it in front of the one that is there, and hands on everything that has nothing to do with these files.

## Programs that stop

`h5.Writer` and `h5.save` give a file its name when all of it is written. `h5.File(path, "r+")` makes each change in one
step, so a program that is killed leaves the file as it was before the change or after it. See
[Writing](writing.md#if-the-program-stops), also for what that does not cover.

## Threads and processes

- An object can be used by several threads at the same time.
- After a fork, a child process can read what was open before. It cannot change files: those belong to the parent, and
  are written to the disk before the fork.
- Files, groups, datasets and `Samples` can be pickled. The other process opens the file again, to read it.
- A read uses all processors that the process may have, and one in a worker of a `DataLoader`. `threads=` changes that.
- One program at a time can change a file.
