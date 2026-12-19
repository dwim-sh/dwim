import Dwim.Tools.Read

/-!
# Read oracle

Answers for the spec of the `read` tool, a line for each line it reads,
so that `difftest read` can ask the code the same and compare. A line is
a read of a file or a request.

A read is the line to start from, the most lines to read, and the file.
The file is written a line at a time. A line is its runs of characters,
joined by `+`, each a letter and how many times it comes, and then its
ending: `;` for a newline, `;;` for a carriage return and a newline, or
nothing for a last line that has none. The letters are `a`, of one byte;
`e`, `w` and `g`, for characters of two, three and four bytes; `t`, a
tab; and `r`, a carriage return:

    read 2 1000 a*3; a*999+e*2;; ; w*5

The answer is what `read` makes of it: the lines the page holds, how
many lines the file has, how many of the lines shown were cut, where the
note says the next page starts, and a hash of the page's lines as it
writes them:

    lines=2-4 total=4 cut=1 next=end text=1c4645958f1acae8

A request is the start and the number of lines a read asks for, `-` for
one left out, and is answered with the line to start from and the most
lines to read, or that the read is refused:

    request - 5000
    start=1 most=1000
-/

open Dwim.Tools.Read

/-- `char?` is the character the letter `letter` stands for. -/
def char? (letter : String) : Option Char :=
  match letter with
  | "a" => some 'a'
  | "e" => some 'é'
  | "w" => some '世'
  | "g" => some '𝄞'
  | "t" => some '\t'
  | "r" => some '\r'
  | _ => none

/-- `run?` is the characters of a run, written as a letter, `*` and how
many. -/
def run? (written : String) : Option (List Char) :=
  match written.splitOn "*" with
  | [letter, n] => do
    let c ← char? letter
    let n ← n.toNat?
    return List.replicate n c
  | _ => none

/-- `line?` is the text of a line with its ending, written as its runs
and its ending. -/
def line? (written : String) : Option String := do
  let (runs, ending) :=
    if written.endsWith ";;" then ((written.dropEnd 2).toString, "\r\n")
    else if written.endsWith ";" then ((written.dropEnd 1).toString, "\n")
    else (written, "")
  let chars ← if runs.isEmpty then some [] else (runs.splitOn "+").mapM run?
  return String.ofList chars.flatten ++ ending

/-- `fnv` is the FNV-1a hash of `text`'s bytes, in 64 bits. -/
def fnv (text : String) : UInt64 :=
  text.toUTF8.foldl (fun h b => (h ^^^ b.toUInt64) * 0x100000001b3) 0xcbf29ce484222325

/-- `hex` is `n` in 16 hexadecimal digits. -/
def hex (n : UInt64) : String :=
  let digits := (Nat.toDigits 16 n.toNat)
  String.ofList (List.replicate (16 - digits.length) '0' ++ digits)

/-- `number?` is the number written, or none for `-`, one left out. -/
def number? (written : String) : Option (Option Nat) :=
  if written = "-" then some none else written.toNat?.map some

/-- `words` is the words of `line`, split at spaces. -/
def words (line : String) : List String := (line.splitOn " ").filter (· ≠ "")

/-- `answer?` is the spec's answer to `line`. -/
def answer? (line : String) : Option String :=
  match words line with
  | ["request", start, count] => do
    let start ← number? start
    let count ← number? count
    match request start count with
    | some (start, most) => return s!"start={start} most={most}"
    | none => return "refused"
  | "read" :: start :: most :: file => do
    let start ← start.toNat?
    let most ← most.toNat?
    let text ← file.mapM line?
    let page := read (lines (String.join text)) start most
    let held := if page.lines.isEmpty then "none" else s!"{page.start}-{page.last}"
    let next := match page.next? with
      | some next => toString next
      | none => if page.lines.isEmpty then "none" else "end"
    return s!"lines={held} total={page.total} cut={page.cut} next={next} text={hex (fnv page.text)}"
  | _ => none

#guard answer? "request - 5000" = some "start=1 most=1000"
#guard answer? "request 3 0" = some "refused"
#guard line? "a*3+e*2;;" = some "aaaéé\r\n"
#guard line? ";" = some "\n"
#guard hex (fnv "") = "cbf29ce484222325"
#guard hex (fnv "a") = "af63dc4c8601ec8c"
#guard (answer? "read 2 1000 a*3; a*999+e*2;; ; w*5").map (·.take 37 |>.toString)
  = some "lines=2-4 total=4 cut=1 next=end text"
#guard (answer? "read 1 2 a*3; a*3; a*3").map (·.take 34 |>.toString)
  = some "lines=1-2 total=3 cut=0 next=3 tex"
#guard (answer? "read 9 5 a*3;").map (·.take 39 |>.toString)
  = some "lines=none total=1 cut=0 next=none text"

def main : IO Unit := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  repeat
    let line ← stdin.getLine
    if line.isEmpty then break
    match answer? line.trimAscii.toString with
    | some answer => stdout.putStrLn answer
    | none => throw <| IO.userError s!"not a case: {line}"
