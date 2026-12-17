"""Build the C++ engine as ndbscan._backend._impl."""
import os
import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

# NDBSCAN_MARCH=<arch> sets -march (wheels use a portable floor); NDBSCAN_MARCH=native
# tunes a source build for this machine. Unset: the compiler's default target.
march = os.environ.get("NDBSCAN_MARCH")

if sys.platform == "win32":
    compile_args = ["/std:c++17", "/O2", "/EHsc", "/DNOMINMAX", "/DWIN32_LEAN_AND_MEAN"]
    link_args = []
else:
    compile_args = ["-std=c++17", "-O3", "-fvisibility=hidden"]
    if march:
        compile_args.append(f"-march={march}")
    link_args = ["-pthread"]
    if os.environ.get("NDBSCAN_SANITIZE"):
        # CI: AddressSanitizer and UndefinedBehaviorSanitizer (run with the ASan
        # runtime preloaded into Python).
        flags = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-fno-sanitize-recover=undefined", "-O1", "-g"]
        compile_args = [a for a in compile_args if a != "-O3"] + flags
        link_args += ["-fsanitize=address,undefined"]
    if sys.platform == "darwin":
        compile_args.append("-mmacosx-version-min=11.0")
    elif sys.platform.startswith("linux") and not os.environ.get("NDBSCAN_SANITIZE"):
        link_args.append("-Wl,--strip-all")


class BuildExt(build_ext):
    def build_extensions(self):
        # A Python built against an Xcode SDK that has since been replaced passes
        # -isysroot to a directory that no longer exists, and the build then cannot
        # find the C++ headers. Drop such flags so the compiler's own SDK is used.
        if sys.platform == "darwin":
            for attr in ("compiler", "compiler_so", "compiler_cxx", "compiler_so_cxx",
                         "linker_so", "linker_so_cxx", "linker_exe", "linker_exe_cxx"):
                args = getattr(self.compiler, attr, None)
                if not args:
                    continue
                kept = []
                skip = False
                for i, a in enumerate(args):
                    if skip:
                        skip = False
                        continue
                    if a == "-isysroot" and i + 1 < len(args) and not os.path.isdir(args[i + 1]):
                        skip = True
                        continue
                    kept.append(a)
                setattr(self.compiler, attr, kept)
        super().build_extensions()


setup(
    ext_modules=[
        Pybind11Extension(
            "ndbscan._backend._impl",
            ["cpp/binding.cpp"],
            include_dirs=["cpp"],
            extra_compile_args=compile_args,
            extra_link_args=link_args,
            cxx_std=17,
        )
    ],
    cmdclass={"build_ext": BuildExt},
)
