# Builds dwim and installs it and its man page under PREFIX:
#
#   make install                     # in ~/.local
#   make install PREFIX=/usr/local   # system-wide, which may need sudo
#   make install GTK=0               # without the optional GTK interface
#
# `make` builds as you, so `make && sudo make install PREFIX=/usr/local`
# builds nothing as root.
#
# Each step prints one line such as `  INSTALL ~/.local/bin/dwim`.
# `make V=1` prints the commands instead.
#
# To see a list of the targets execute "make help".

PREFIX ?= $(HOME)/.local
BINDIR ?= $(PREFIX)/bin
MANDIR ?= $(PREFIX)/share/man
CHECK_JOBS ?= $(shell getconf _NPROCESSORS_ONLN)
PKG_CONFIG ?= pkg-config

# Build the desktop interface when GTK's development libraries are here.
# GTK=0 leaves it out; GTK=1 requires it even if the probe fails.
GTK ?= $(shell $(PKG_CONFIG) --exists gtk4 >/dev/null 2>&1 && echo 1 || echo 0)
GTK_ENABLED := $(GTK)
CARGO_FEATURES = $(if $(filter 1,$(GTK_ENABLED)),--features gtk)

BINARY = target/release/dwim
BUILD_CONFIG = target/release/.dwim-build
SOURCES = Makefile Cargo.toml Cargo.lock rust-toolchain.toml build.rs lib.rs \
	$(wildcard */*.rs */*/*.rs */*/*/*.rs ui/gtk/*.css gpu/*/kernels/*)

# $(Q) hides a command, and $(call msg,VERB,what) announces it. With V=1
# the command is shown instead; with `make -s` nothing is.
ifeq ($(V),1)
  Q =
  msg =
else
  Q = @
  msg = @printf '  %-8s %s\n' '$(1)' '$(2)'
endif
ifneq ($(findstring s,$(firstword -$(MAKEFLAGS))),)
  msg =
endif

all: $(BINARY)

# The record is written after the binary, so a build outside make also
# causes Cargo to check the features again. An unchanged `make install`
# still needs no Cargo invocation, including after `make` before sudo.
ifneq ($(shell test $(BUILD_CONFIG) -nt $(BINARY) && cat $(BUILD_CONFIG)),gtk=$(GTK_ENABLED))
$(BINARY): FORCE
endif

# Brief documentation of the targets, shown by `make help`.
help:
	@echo '  all       - Build the binary (release)'
	@echo '  install   - Install the binary and the man page under PREFIX'
	@echo '              GTK is detected automatically; GTK=0 disables it'
	@echo '  uninstall - Remove what `make install` installed'
	@echo '  test      - Run the test suite with nextest, then the doc tests'
	@echo '  check     - Check the format, lints, tests, Lean specs, and the code'
	@echo '              against the specs with difftest'
	@echo '  specs     - Check the Lean specs: examples and proofs'
	@echo '  coverage-<subject> - Line coverage of a test (test, compaction, read)'
	@echo '  mac       - Build the Mac app in target/Dwim.app'
	@echo '  mac-test  - Test the Mac app; mac-fmt checks its format'
	@echo '  mac-dist  - Make the disk image of the Mac app to publish'
	@echo '  site      - Build the Lean specs as a web site'
	@echo '  clean     - Remove build artifacts'

$(BINARY): $(SOURCES)
	$(call msg,CARGO,$@)
	$(Q)cargo build --release --locked $(CARGO_FEATURES)
	$(Q)touch $@
	$(Q)printf 'gtk=%s\n' '$(GTK_ENABLED)' > $(BUILD_CONFIG)

install: all
	$(call msg,INSTALL,$(DESTDIR)$(BINDIR)/dwim)
	$(Q)install -d $(DESTDIR)$(BINDIR)
	$(Q)install -m 755 $(BINARY) $(DESTDIR)$(BINDIR)/dwim
	$(call msg,INSTALL,$(DESTDIR)$(MANDIR)/man1/dwim.1)
	$(Q)install -d $(DESTDIR)$(MANDIR)/man1
	$(Q)install -m 644 man/dwim.1 $(DESTDIR)$(MANDIR)/man1/dwim.1

uninstall:
	$(call msg,RM,$(DESTDIR)$(BINDIR)/dwim)
	$(Q)rm -f $(DESTDIR)$(BINDIR)/dwim
	$(call msg,RM,$(DESTDIR)$(MANDIR)/man1/dwim.1)
	$(Q)rm -f $(DESTDIR)$(MANDIR)/man1/dwim.1

test:
	$(call msg,TEST,dwim)
	$(Q)cargo nextest run
	$(Q)cargo test --doc

# Cargo coordinates its builds through its own lock. Tests can run while
# the other Cargo commands build, and Lean builds alongside Rust. Honor an
# explicit make -j; otherwise use the machine's CPUs for a plain make check.
check:
	$(Q)$(MAKE) --no-print-directory $(if $(filter -j%,$(MAKEFLAGS)),,-j$(CHECK_JOBS)) fmt clippy test difftest-compaction difftest-read

fmt:
	$(call msg,FMT,dwim)
	$(Q)cargo fmt --check

clippy:
	$(call msg,CLIPPY,dwim)
	$(Q)cargo clippy --all-targets -- -D warnings

specs:
	$(call msg,LAKE,specs)
	$(Q)cd specs && lake build

# `make difftest-SUBJECT` checks one subject against its reference, as
# `difftest SUBJECT` does: `make difftest-compaction` checks the code of
# compaction against its Lean spec, and `make difftest-read` that of the
# `read` tool against its own.
difftest-compaction difftest-read: specs

difftest-%:
	$(call msg,DIFFTEST,$*)
	$(Q)cargo run --quiet --bin difftest $*

# `make coverage-SUBJECT` runs a test under line coverage, as `scripts/coverage`
# does: `make coverage-test` runs the tests, `make coverage-compaction` the
# compaction difftest, `make coverage-read` the read one. Arguments are
# passed to the command, e.g.
# `make coverage-compaction COVERAGE_ARGS="--random"`.
coverage-%:
	$(call msg,COVERAGE,$*)
	$(Q)scripts/coverage $* $(COVERAGE_ARGS)

site:
	$(call msg,LAKE,specs/site)
	$(Q)cd specs/site && lake query :literateHtml

clean:
	$(call msg,CLEAN,target)
	$(Q)cargo clean

.PHONY: help all install uninstall test check fmt clippy specs site clean FORCE

# The desktop app for the Mac, with the core in it. `mac` is to work on it
# and `mac-dist` makes the disk image to publish.
.PHONY: mac mac-dist mac-test mac-fmt
mac:
	$(Q)scripts/mac-app

mac-dist:
	$(Q)scripts/mac-dist

mac-fmt:
	$(Q)cd desktop/mac && xcrun swift-format lint --strict --recursive App Client Code Icon Map Tests Theme

# Without Xcode, Swift has to be told where its testing library is.
TOOLS := $(shell xcode-select -p 2>/dev/null)/Library/Developer
mac-test:
	swift test --package-path desktop/mac -Xswiftc -F$(TOOLS)/Frameworks \
		-Xlinker -F$(TOOLS)/Frameworks \
		-Xlinker -rpath -Xlinker $(TOOLS)/Frameworks \
		-Xlinker -rpath -Xlinker $(TOOLS)/usr/lib
