/-!
# Read

The model sees a file only through the `read` tool. A file can be longer
than the model's context window, so a read gives a *page* of it: some of
its lines, each under its number, and a *note* of where the page sits in
the file and where the next page starts. The model edits by the lines it
was shown, and takes what it was shown for what the file holds.

## Intents

1. **A read shows the file as it is.** The model edits what it read. A
   line under the wrong number, a line left out, or a line that differs
   from the file's sends the edit to the wrong place.
2. **A read never takes more than a page of the context.** The window
   is what the model works in. No file, however long its lines or however
   many, may fill it in one call.
3. **A read never passes off a part as the whole.** A model that takes a
   part of a file for all of it concludes that what it did not see is
   not there. Whatever a page leaves out, the page says so.
4. **Following the note reads the whole file, once.** The model never
   has to guess a range: it reads from the first line, then from where
   each note says, and has seen every line when a note says the file has
   ended.

## The design

A file is its lines. A read is asked for with the line to start from and
how many lines at most:

1. The page holds the lines from the start: as many as asked for, and no
   more than 1,000, or fewer if they would take more than 48 KB. It
   holds at least one line, if the file has one there.
2. A line longer than 1,000 bytes is *cut*: shown by its start, with a
   mark at the end.
3. The note says which lines the page holds, how many lines the file
   has, how many of the lines shown were cut, and either the line the
   next page starts at or that the file has ended.

See `tools/read.rs`.
-/

namespace Dwim.Tools.Read

/-! ## Limits

A page has three limits. The examples use them as they are, so some of
the examples are of files with hundreds of lines.
-/

/-- `pageLines` is the most lines a page holds. -/
def pageLines : Nat := 1000

/-- `pageBytes` is the most bytes a page takes: 48 KB. -/
def pageBytes : Nat := 48 * 1024

/-- `lineBytes` is the most bytes of a line a page shows. -/
def lineBytes : Nat := 1000

/-! ## Lines

A file is a text, and its lines are what its newlines end. A last line
without a newline is a line all the same, and a file that ends in a
newline has no empty line after it. A line is taken without its ending,
whether that is a newline or a carriage return and a newline.

From here on a file is the list of its lines.
-/

/-- `lines` is the lines of `text`, each without its ending. -/
def lines (text : String) : List String :=
  let pieces := text.splitOn "\n"
  let pieces := if pieces.getLast? = some "" then pieces.dropLast else pieces
  pieces.map fun line => if line.endsWith "\r" then (line.dropEnd 1).toString else line

#guard lines "" = []
#guard lines "fn main() {\n}\n" = ["fn main() {", "}"]
-- A last line without a newline counts.
#guard lines "one\ntwo" = ["one", "two"]
-- An empty line is a line, and so is each of two at the end.
#guard lines "one\n\n" = ["one", ""]
-- A line's ending may be a carriage return and a newline.
#guard lines "one\r\ntwo\r\n" = ["one", "two"]

/-! ## Showing a line

A line within 1,000 bytes is shown as it is. A longer one is cut: the
page shows as many of its characters, from its start, as fit in 1,000
bytes, and then a mark. It is cut between characters, never within one,
so what is shown of it is still text.
-/

/-- `bytes` is the bytes `text` takes, in UTF-8. -/
def bytes (text : String) : Nat := (text.toList.map Char.utf8Size).sum

#guard bytes "naïve" = 6
#guard bytes "naïve" = "naïve".utf8ByteSize

/-- `fit` is the characters at the start of `chars` that fit in `budget`
bytes. -/
def fit (budget : Nat) : List Char → List Char
  | [] => []
  | c :: cs => if c.utf8Size ≤ budget then c :: fit (budget - c.utf8Size) cs else []

/-- `mark` is what a cut line ends in. -/
def mark : Char := '…'

/-- `long` is whether `line` is longer than a page shows. -/
def long (line : String) : Bool := lineBytes < bytes line

/-- `shown` is `line` as a page shows it: as it is, or, if it is long,
cut to the characters that fit, with the mark after them. -/
def shown (line : String) : String :=
  if long line then String.ofList (fit lineBytes line.toList ++ [mark]) else line

/-- `repeated` is `text` written `n` times, for the examples. -/
def repeated (n : Nat) (text : String) : String := String.join (List.replicate n text)

#guard shown "let x = 1;" = "let x = 1;"
#guard shown (repeated 1000 "x") = repeated 1000 "x"
#guard shown (repeated 1001 "x") = repeated 1000 "x" ++ "…"
-- A line of 501 characters of two bytes each is cut after 500 of them.
#guard shown (repeated 501 "é") = repeated 500 "é" ++ "…"
-- A character that would straddle the limit is left out whole: 999 bytes
-- are shown, not 1,000 and half of a character.
#guard shown ("x" ++ repeated 500 "é") = "x" ++ repeated 499 "é" ++ "…"

/-! ## What a page takes

A page shows each line after its number and a tab, and ends it with a
newline. So a line takes the digits of its number, the bytes of what is
shown of it, and two bytes more.
-/

/-- `digits` is how many digits the number `n` is written in. -/
def digits (n : Nat) : Nat := if n < 10 then 1 else 1 + digits (n / 10)

#guard digits 7 = 1
#guard digits 1000 = 4

/-- `entry` is the line `line`, shown, as a page writes it under the
number `n`. -/
def entry (n : Nat) (line : String) : String := s!"{n}\t{line}\n"

/-- `cost` is the bytes the line `line`, shown, takes in a page under
the number `n`. -/
def cost (n : Nat) (line : String) : Nat := digits n + 1 + bytes line + 1

/-- `costs` is the bytes each of `lines`, shown, takes in a page, when
the first is under the number `n`. -/
def costs (n : Nat) : List String → List Nat
  | [] => []
  | line :: lines => cost n line :: costs (n + 1) lines

/-- `size` is the bytes `lines`, shown, take in a page, when the first is
under the number `n`. -/
def size (n : Nat) (lines : List String) : Nat := (costs n lines).sum

#guard entry 12 "let x = 1;" = "12\tlet x = 1;\n"
#guard cost 12 "let x = 1;" = 14
#guard cost 12 "let x = 1;" = bytes (entry 12 "let x = 1;")
#guard size 9 ["a", "bc"] = bytes (entry 9 "a" ++ entry 10 "bc")

/-! ## Selecting the lines

The page holds the lines from the start, so selecting them means
choosing how many. It is as many as the read asks for, if the file has
that many from there and they fit in 48 KB, and otherwise the most that
do fit. If not even the first fits, the page holds the first alone: a
read from a line of the file always shows that line.
-/

/-- `count` is how many of `rest`, the lines of the file from line
`start`, a page of at most `most` lines holds. -/
def count (start most : Nat) (rest : List String) : Nat :=
  let limit := min most rest.length
  let costs := costs start (rest.map shown)
  let fits := (List.range (limit + 1)).reverse.find? fun k => (costs.take k).sum ≤ pageBytes
  max (fits.getD 0) (min 1 limit)

#guard count 1 1000 ["a", "b", "c"] = 3
#guard count 1 2 ["a", "b", "c"] = 2
#guard count 1 1000 [] = 0
-- Each of 100 lines of 900 bytes takes 903 or 904, and 54 of them fit
-- in 48 KB: 9 lines of 903 and 45 of 904 take 48,807 of the 49,152.
#guard count 1 1000 (List.replicate 100 (repeated 900 "x")) = 54
#guard size 1 (List.replicate 54 (repeated 900 "x")) = 48807
#guard size 1 (List.replicate 55 (repeated 900 "x")) = 49711

/-! ## A page

A page is what a read gives: the lines it holds, as they are shown, and
what its note says of them.
-/

/-- A `Page` is what a read gives: the line it was asked to `start`
from; its `lines`, as they are shown, the first of them line `start`;
the `total`, how many lines the file has; and how many of the lines
shown were `cut`. -/
structure Page where
  start : Nat
  lines : List String
  total : Nat
  cut : Nat
  deriving DecidableEq, Repr

namespace Page

/-- `last` is the number of the last line the page holds. -/
def last (p : Page) : Nat := p.start + p.lines.length - 1

/-- `next?` is the line the note says the next page starts at, or none
if it says none: when the page holds the file's last line, or no line. -/
def next? (p : Page) : Option Nat :=
  if !p.lines.isEmpty && p.last < p.total then some (p.last + 1) else none

/-- `text` is the lines of the page as it writes them, each under its
number. -/
def text (p : Page) : String :=
  String.join (p.lines.zipIdx.map fun (line, i) => entry (p.start + i) line)

/-- `bytes` is the bytes the lines of the page take. -/
def bytes (p : Page) : Nat := size p.start p.lines

end Page

/-- `read` is the page of `file` from line `start`, of at most `most`
lines. Lines are counted from 1. -/
def read (file : List String) (start most : Nat) : Page :=
  let rest := file.drop (start - 1)
  let held := rest.take (count start most rest)
  { start, lines := held.map shown, total := file.length, cut := held.countP long }

/-! ## The request

A read names the line to start from and how many lines to read, or
leaves either out. Without a start it is from the first line, and a
start of 0 is the first line too. Without a number of lines it is a
page, and more than a page is a page. A read of no lines is refused.
-/

/-- `request` is the line to start from and the most lines to read, for
a read that asks for `start` and `lines`, either of which may be left
out; or none, for a read that is refused. -/
def request (start lines : Option Nat) : Option (Nat × Nat) :=
  if lines = some 0 then none
  else some (max 1 (start.getD 1), min pageLines (lines.getD pageLines))

#guard request none none = some (1, 1000)
#guard request (some 40) none = some (40, 1000)
#guard request (some 0) (some 20) = some (1, 20)
#guard request none (some 5000) = some (1, 1000)
#guard request (some 40) (some 0) = none

/-! ## An example

The examples follow one file, a short program whose third line is a
string of 1,200 bytes.
-/

def source : List String := [
  "fn main() {",
  "    let greeting = \"hello\";",
  "    let data = \"" ++ repeated 1200 "x" ++ "\";",
  "    println!(\"{greeting}\");",
  "}"]

/-- `whole` is a read of the example file from its first line. -/
def whole := read source 1 pageLines

#guard whole.lines.length = 5
#guard whole.total = 5
-- The third line is cut, and the note counts it.
#guard whole.cut = 1
#guard whole.lines[2]? = some ("    let data = \"" ++ repeated 984 "x" ++ "…")
-- The page holds the file's last line, so the note names no next page.
#guard whole.next? = none

/-- `first` is a read of the first two lines of the example file. -/
def first := read source 1 2

#guard first.text = "1\tfn main() {\n2\t    let greeting = \"hello\";\n"
#guard first.bytes = bytes first.text
#guard first.next? = some 3

/-- `after` is a read from past the end of the example file. -/
def after := read source 6 pageLines

#guard after.lines = [] ∧ after.total = 5 ∧ after.next? = none

/-! ## Following the note

The model reads a file by reading from its first line, and then from
the line each note says the next page starts at, until a note says
none.
-/

/-- `follow` is the pages read from line `start` of `file` on, each from
where the note of the one before says the next starts, at most `reads`
of them, each of at most `most` lines. -/
def follow (file : List String) (most : Nat) : (reads start : Nat) → List Page
  | 0, _ => []
  | reads + 1, start =>
    let page := read file start most
    page :: match page.next? with
      | some next => follow file most reads next
      | none => []

/-- `readAll` is the pages read from the first line of `file` on. It
allows a read for each line and one more, which is as many as any file
takes. -/
def readAll (file : List String) (most : Nat) : List Page :=
  follow file most (file.length + 1) 1

-- Two lines at a time, the example file takes three reads.
#guard (readAll source 2).map (·.start) = [1, 3, 5]
#guard (readAll source 2).map (·.lines.length) = [2, 2, 1]
#guard (readAll source 2).map (·.next?) = [some 3, some 5, none]

/-! # The intents, proved

## Lemmas
-/

theorem fit_bytes (budget : Nat) (chars : List Char) :
    ((fit budget chars).map Char.utf8Size).sum ≤ budget := by
  induction chars generalizing budget with
  | nil => simp [fit]
  | cons c cs ih =>
    simp only [fit]
    split
    · have := ih (budget - c.utf8Size)
      simp only [List.map_cons, List.sum_cons]
      omega
    · simp

theorem fit_prefix (budget : Nat) (chars : List Char) : fit budget chars <+: chars := by
  induction chars generalizing budget with
  | nil => simp [fit]
  | cons c cs ih =>
    simp only [fit]
    split
    · exact List.cons_prefix_cons.mpr ⟨rfl, ih _⟩
    · exact List.nil_prefix

/-- `shown_bytes` says a line as it is shown takes at most 1,000 bytes
and the mark's three. -/
theorem shown_bytes (line : String) : bytes (shown line) ≤ lineBytes + 3 := by
  unfold shown
  split
  · have := fit_bytes lineBytes line.toList
    have hm : mark.utf8Size = 3 := by decide
    simp only [bytes, String.toList_ofList, List.map_append, List.sum_append, List.map_cons,
      List.map_nil, List.sum_cons, List.sum_nil, hm]
    omega
  · rename_i h
    simp only [long, decide_eq_true_eq] at h
    omega

/-- `digits_le` says a number below `10 ^ (k + 1)` is written in at most
`k + 1` digits. -/
theorem digits_le (k n : Nat) (h : n < 10 ^ (k + 1)) : digits n ≤ k + 1 := by
  induction k generalizing n with
  | zero =>
    unfold digits
    simp at h
    simp [h]
  | succ k ih =>
    unfold digits
    split
    · omega
    · have := ih (n / 10) (Nat.div_lt_of_lt_mul (by rw [Nat.pow_succ] at h; omega))
      omega

/-- `cost_le` says a line as it is shown, under a number of 64 bits,
takes at most 1,025 bytes of a page. -/
theorem cost_le (n : Nat) (line : String) (h : n < 2 ^ 64) : cost n (shown line) ≤ 1025 := by
  have hd := digits_le 19 n (by omega)
  have hb := shown_bytes line
  simp only [cost, lineBytes] at *
  omega

theorem costs_take (n k : Nat) (lines : List String) :
    (costs n lines).take k = costs n (lines.take k) := by
  induction lines generalizing n k with
  | nil => simp [costs]
  | cons l ls ih =>
    cases k with
    | zero => simp [costs]
    | succ k => simp [costs, ih]

theorem costs_length (n : Nat) (lines : List String) : (costs n lines).length = lines.length := by
  induction lines generalizing n with
  | nil => simp [costs]
  | cons l ls ih => simp [costs, ih]

/-- `count_le` says a page holds no more lines than it may, and no more
than there are. -/
theorem count_le (start most : Nat) (rest : List String) :
    count start most rest ≤ min most rest.length := by
  simp only [count]
  cases hf : (List.range (min most rest.length + 1)).reverse.find?
      (fun k => decide (((costs start (rest.map shown)).take k).sum ≤ pageBytes)) with
  | none => simp only [Option.getD_none]; omega
  | some k =>
    have := List.mem_of_find?_eq_some hf
    simp only [List.mem_reverse, List.mem_range] at this
    simp only [Option.getD_some]
    omega

/-- `count_pos` says a page holds a line, if it may and there is one. -/
theorem count_pos (start most : Nat) (rest : List String) (hmost : 0 < most) (hrest : rest ≠ []) :
    0 < count start most rest := by
  have : 0 < rest.length := List.length_pos_iff.mpr hrest
  simp only [count]
  omega

/-- `count_fits` says the lines a page holds fit in 48 KB, when the
first is under a number of 64 bits. -/
theorem count_fits (start most : Nat) (rest : List String) (hstart : rest ≠ [] → start < 2 ^ 64) :
    size start ((rest.take (count start most rest)).map shown) ≤ pageBytes := by
  have hone : ∀ k, k ≤ 1 → size start ((rest.take k).map shown) ≤ pageBytes := by
    intro k hk
    cases rest with
    | nil => simp [size, costs, pageBytes]
    | cons l ls =>
      have := cost_le start l (hstart (by simp))
      have hk : k = 0 ∨ k = 1 := by omega
      rcases hk with rfl | rfl <;> simp [size, costs, pageBytes] <;> omega
  simp only [count]
  cases hf : (List.range (min most rest.length + 1)).reverse.find?
      (fun k => decide (((costs start (rest.map shown)).take k).sum ≤ pageBytes)) with
  | none =>
    simp only [Option.getD_none]
    exact hone _ (by omega)
  | some k =>
    have hk := List.find?_some hf
    simp only [decide_eq_true_eq] at hk
    simp only [Option.getD_some]
    by_cases h : min 1 (min most rest.length) ≤ k
    · rw [Nat.max_eq_left h, size, List.map_take, ← costs_take]
      exact hk
    · rw [Nat.max_eq_right (by omega)]
      exact hone _ (by omega)

theorem read_lines_eq (file : List String) (start most : Nat) :
    (read file start most).lines
      = ((file.drop (start - 1)).take (count start most (file.drop (start - 1)))).map shown := rfl

theorem read_length (file : List String) (start most : Nat) :
    (read file start most).lines.length = count start most (file.drop (start - 1)) := by
  have := count_le start most (file.drop (start - 1))
  simp only [read_lines_eq, List.length_map, List.length_take]
  omega

theorem isEmpty_length {α : Type} (l : List α) : l.isEmpty = decide (l.length = 0) := by
  cases l <;> simp

/-- `next_eq` is what the note names as the next page's start, by how
many lines the page holds. -/
theorem next_eq (file : List String) (start most : Nat) (hstart : 1 ≤ start) :
    (read file start most).next? =
      if 0 < count start most (file.drop (start - 1)) ∧
          start + count start most (file.drop (start - 1)) - 1 < file.length
      then some (start + count start most (file.drop (start - 1))) else none := by
  have hs : (read file start most).start = start := rfl
  have ht : (read file start most).total = file.length := rfl
  unfold Page.next? Page.last
  rw [isEmpty_length, read_length, hs, ht]
  by_cases h0 : count start most (file.drop (start - 1)) = 0
  · simp [h0]
  · by_cases h : start + count start most (file.drop (start - 1)) - 1 < file.length
    · simp only [h0, h, decide_false, decide_true, Bool.not_false, Bool.and_self, ite_true,
        Nat.pos_of_ne_zero h0, and_self, Option.some.injEq]
      omega
    · simp [h0, h]

/-! ## Intent 1: A read shows the file as it is

Precisely: the lines of a page are lines of the file, one after the
other from the line the read starts at, with none left out, so the
line under each number is the file's line of that number; a line is
shown as it is, or, if it is longer than 1,000 bytes, by its start and
the mark; and the note's total is the number of lines the file has.

What Lean does not check here is the bytes on disk. A file's bytes that
are not UTF-8 are shown as replacement characters, and the spec starts
from the text they make.
-/

/-- `read_shows` says **the line under each number is the file's line of
that number.** The page's line `i`, counting from 0, is under the number
`start + i`, and it is the file's line `start + i`, as it is shown. -/
theorem read_shows (file : List String) (start most i : Nat)
    (hi : i < (read file start most).lines.length) :
    ∃ line, file[start - 1 + i]? = some line ∧
      (read file start most).lines[i]? = some (shown line) := by
  rw [read_length] at hi
  have hle := count_le start most (file.drop (start - 1))
  have hlen : start - 1 + i < file.length := by
    simp only [List.length_drop] at hle
    omega
  refine ⟨file[start - 1 + i], List.getElem?_eq_getElem hlen, ?_⟩
  simp [read_lines_eq, hi, List.getElem?_eq_getElem hlen]

/-- `read_in_order` says **the page holds the lines from the start, with
none left out.** Its lines are the first of the file's lines from line
`start` on, each as it is shown. -/
theorem read_in_order (file : List String) (start most : Nat) :
    ∃ k, (read file start most).lines = ((file.drop (start - 1)).take k).map shown :=
  ⟨_, rfl⟩

/-- `shown_whole` says **a line within 1,000 bytes is shown as it is.**
-/
theorem shown_whole (line : String) (h : long line = false) : shown line = line := by
  simp [shown, h]

/-- `shown_start` says **a longer line is shown by its start, then the
mark.** What comes before the mark is the start of the line, between two
of its characters, within 1,000 bytes. -/
theorem shown_start (line : String) (h : long line = true) :
    ∃ kept, (shown line).toList = kept ++ [mark] ∧ kept <+: line.toList ∧
      (kept.map Char.utf8Size).sum ≤ lineBytes :=
  ⟨fit lineBytes line.toList, by simp [shown, h], fit_prefix _ _, fit_bytes _ _⟩

/-- `read_total` says **the note's total is the number of lines the file
has.** -/
theorem read_total (file : List String) (start most : Nat) :
    (read file start most).total = file.length := rfl

/-!
In the example file, the page from line 3 has the file's third and
fourth lines under 3 and 4, the third by its start:
-/

#guard (read source 3 2).text
  = "3\t    let data = \"" ++ repeated 984 "x" ++ "…\n4\t    println!(\"{greeting}\");\n"

/-! ## Intent 2: A read never takes more than a page of the context

Precisely: a page holds at most as many lines as the read asks for, and
its lines take at most 48 KB, whatever the file.

The design shows the first line whatever it takes, and still the bound
has no exception: a line is cut at 1,000 bytes, so with its number it
takes at most 1,025, and one line always fits. The bound is for a file
of fewer than 2⁶⁴ lines, whose numbers are written in at most 20 digits;
the code counts lines in 64 bits.
-/

/-- `read_lines_le` says **a page holds at most as many lines as the
read asks for.** -/
theorem read_lines_le (file : List String) (start most : Nat) :
    (read file start most).lines.length ≤ most := by
  have := count_le start most (file.drop (start - 1))
  rw [read_length]
  omega

/-- `request_le` says **a read asks for at most 1,000 lines.** -/
theorem request_le (start lines : Option Nat) (from_ most : Nat)
    (h : request start lines = some (from_, most)) : most ≤ pageLines := by
  simp only [request] at h
  split at h
  · simp at h
  · simp only [Option.some.injEq, Prod.mk.injEq] at h
    omega

/-- `read_bytes` says **the lines of a page take at most 48 KB.** -/
theorem read_bytes (file : List String) (start most : Nat) (hfile : file.length < 2 ^ 64) :
    (read file start most).bytes ≤ pageBytes := by
  apply count_fits
  intro hrest
  show start < 2 ^ 64
  have : 0 < (file.drop (start - 1)).length := List.length_pos_iff.mpr hrest
  simp only [List.length_drop] at this
  omega

/-!
A file of 300 lines of 900 bytes takes more than 256 KB. A read of it
gives 54 lines, in less than 48 KB:
-/

def large : List String := List.replicate 300 (repeated 900 "x")

#guard (read large 1 pageLines).lines.length = 54
#guard (read large 1 pageLines).bytes = 48807
#guard (read large 1 pageLines).next? = some 55

/-! ## Intent 3: A read never passes off a part as the whole

Precisely: a page can leave out the lines after its last, the lines
before its first, and the rest of a line it cut. For each, the note says
so. It names a next page unless the page holds the file's last line; it
gives the number of its first line, which the model asked for, and the
total; and it counts the lines that were cut, which are exactly the
lines not shown as they are. A read from past the end of the file shows
nothing, and still says how many lines there are.
-/

/-- `read_next` says **the note names a next page unless the page holds
the file's last line.** When the page holds a line, either its last line
is the file's last and the note names no next page, or the note names
the line after its last, which is a line of the file. -/
theorem read_next (file : List String) (start most : Nat) (hstart : 1 ≤ start)
    (hlines : (read file start most).lines ≠ []) :
    ((read file start most).last = file.length ∧ (read file start most).next? = none) ∨
      ((read file start most).last < file.length ∧
        (read file start most).next? = some ((read file start most).last + 1)) := by
  have hpos : 0 < (read file start most).lines.length := List.length_pos_iff.mpr hlines
  have hle := count_le start most (file.drop (start - 1))
  simp only [List.length_drop] at hle
  have hlast : (read file start most).last = start + count start most (file.drop (start - 1)) - 1 := by
    simp only [Page.last, read_length]
    rfl
  rw [read_length] at hpos
  rw [hlast, next_eq file start most hstart]
  by_cases h : start + count start most (file.drop (start - 1)) - 1 < file.length
  · exact Or.inr ⟨h, by simp only [hpos, h, and_self, ite_true, Option.some.injEq]; omega⟩
  · exact Or.inl ⟨by omega, by simp [h]⟩

/-- `read_cut` says **the note counts the lines that were cut.** Its
count is of the long lines among those the page holds. -/
theorem read_cut (file : List String) (start most : Nat) :
    (read file start most).cut
      = (((file.drop (start - 1)).take (read file start most).lines.length).countP long) := by
  have hle := count_le start most (file.drop (start - 1))
  rw [read_length]
  rfl

/-- `read_nothing` says **a read from past the end shows nothing, and
says how many lines there are.** -/
theorem read_nothing (file : List String) (start most : Nat) (h : file.length < start) :
    (read file start most).lines = [] ∧ (read file start most).total = file.length ∧
      (read file start most).next? = none := by
  have hl : (read file start most).lines = [] := by
    simp [read_lines_eq, List.drop_eq_nil_of_le (show file.length ≤ start - 1 by omega)]
  exact ⟨hl, rfl, by simp [Page.next?, hl]⟩

/-!
With `shown_whole`, the count leaves nothing out: a line the note does
not count as cut is not long, and is shown as it is. In the example
file, a read of the first two lines says there are five, and where the
rest starts; and the whole file's page counts the line it cut:
-/

#guard first.total = 5 ∧ first.next? = some 3
#guard whole.cut = 1 ∧ (source.filter long).length = 1

/-! ## Intent 4: Following the note reads the whole file, once

Precisely: a read from a line of the file shows that line, so the next
page starts further on, and following the notes ends; and the lines of
the pages read from the first line on, one page after the other, are
the lines of the file, each once, in the file's order, each as it is
shown. A file takes at most a read for each of its lines.

This is for a file that stays as it is between the reads. A file that
changes under them is another file from then on, and the numbers of
its lines with it.
-/

/-- `read_progress` says **a read from a line of the file shows that
line.** So the note of a page never sends the model back to where the
page started. -/
theorem read_progress (file : List String) (start most : Nat) (hstart : 1 ≤ start)
    (hfile : start ≤ file.length) (hmost : 0 < most) :
    0 < (read file start most).lines.length := by
  rw [read_length]
  apply count_pos _ _ _ hmost
  apply List.ne_nil_of_length_pos
  simp only [List.length_drop]
  omega

theorem follow_covers (file : List String) (most : Nat) (hmost : 0 < most) (reads start : Nat)
    (hstart : 1 ≤ start) (hreads : file.length ≤ start - 1 + reads) :
    (follow file most reads start).flatMap (·.lines) = (file.drop (start - 1)).map shown := by
  induction reads generalizing start with
  | zero =>
    simp [follow, List.drop_eq_nil_of_le (show file.length ≤ start - 1 by omega)]
  | succ reads ih =>
    have hle := count_le start most (file.drop (start - 1))
    simp only [List.length_drop] at hle
    have hn := next_eq file start most hstart
    by_cases h : 0 < count start most (file.drop (start - 1)) ∧
        start + count start most (file.drop (start - 1)) - 1 < file.length
    · rw [ite_eq_left_of_eq_true _ _ (eq_true h)] at hn
      simp only [follow, hn, List.flatMap_cons]
      rw [ih (start + count start most (file.drop (start - 1))) (by omega) (by omega),
        read_lines_eq, ← List.map_append]
      have hd : file.drop (start + count start most (file.drop (start - 1)) - 1)
          = (file.drop (start - 1)).drop (count start most (file.drop (start - 1))) := by
        rw [List.drop_drop]
        congr 1
        omega
      rw [hd, List.take_append_drop]
    · rw [ite_eq_right_of_eq_false _ _ (eq_false h)] at hn
      simp only [follow, hn, List.flatMap_cons, List.flatMap_nil, List.append_nil, read_lines_eq]
      by_cases h0 : 0 < count start most (file.drop (start - 1))
      · rw [List.take_of_length_le (by simp only [List.length_drop]; omega)]
      · have hnil : file.drop (start - 1) = [] := by
          apply Classical.byContradiction
          intro hne
          have := count_pos start most _ hmost hne
          omega
        simp [hnil]

theorem follow_ends (file : List String) (most : Nat) (hmost : 0 < most) (reads start : Nat)
    (hstart : 1 ≤ start) (hreads : file.length < start - 1 + (reads + 1)) :
    ∃ page, (follow file most (reads + 1) start).getLast? = some page ∧ page.next? = none := by
  induction reads generalizing start with
  | zero =>
    have hle := count_le start most (file.drop (start - 1))
    simp only [List.length_drop] at hle
    have hnone : (read file start most).next? = none := by
      rw [next_eq file start most hstart]
      simp only [ite_eq_right_iff, reduceCtorEq, imp_false]
      omega
    exact ⟨read file start most, by simp [follow, hnone], hnone⟩
  | succ reads ih =>
    have hle := count_le start most (file.drop (start - 1))
    simp only [List.length_drop] at hle
    cases hn : (read file start most).next? with
    | none => exact ⟨read file start most, by simp [follow, hn], hn⟩
    | some next =>
      have hnext := next_eq file start most hstart
      rw [hn] at hnext
      split at hnext
      · rename_i h
        simp only [Option.some.injEq] at hnext
        obtain ⟨page, hlast, hpage⟩ := ih next (by omega) (by omega)
        refine ⟨page, ?_, hpage⟩
        rw [follow, hn]
        simp only [List.getLast?_cons, hlast, Option.getD_some]
      · simp at hnext

/-- `readAll_covers` says **the pages read by following the notes hold
every line of the file, once each, in order.** One page after the
other, their lines are the file's lines, each as it is shown. -/
theorem readAll_covers (file : List String) (most : Nat) (hmost : 0 < most) :
    (readAll file most).flatMap (·.lines) = file.map shown := by
  simpa [readAll] using follow_covers file most hmost (file.length + 1) 1 (by omega) (by omega)

/-- `readAll_ends` says **following the notes ends, within a read for
each line and one more.** The last of the pages names no next page. -/
theorem readAll_ends (file : List String) (most : Nat) (hmost : 0 < most) :
    ∃ page, (readAll file most).getLast? = some page ∧ page.next? = none :=
  follow_ends file most hmost file.length 1 (by omega) (by omega)

/-!
The example file read two lines at a time comes whole, in three pages;
and the large one, 300 lines that a page holds 54 of, in 6:
-/

#guard (readAll source 2).flatMap (·.lines) = source.map shown
#guard (readAll large pageLines).length = 6
#guard (readAll large pageLines).flatMap (·.lines) = large.map shown

end Dwim.Tools.Read
