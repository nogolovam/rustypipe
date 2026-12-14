"""Raw text of a CoNLL-U file: the `# text` comments, sentences joined by a space,
paragraphs (`# newpar`, `# newdoc`) separated by an empty line.

Usage: python raw_text.py <input.conllu> <output.txt>
"""

import sys


def raw_text(conllu):
    paragraphs, current = [], []
    for line in conllu.split("\n"):
        if line.startswith("# newpar") or line.startswith("# newdoc"):
            if current:
                paragraphs.append(" ".join(current))
                current = []
        elif line.startswith("# text = "):
            current.append(line[len("# text = "):])
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs) + "\n"


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as input_file:
        text = raw_text(input_file.read())
    with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as output_file:
        output_file.write(text)
