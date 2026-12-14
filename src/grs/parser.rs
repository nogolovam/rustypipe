//! Parser for Grew `.grs` files, restricted to the constructs of the conversion rules.

use std::path::{Path, PathBuf};

use super::ast::*;

#[derive(Debug, Clone, PartialEq)]
pub struct Error {
    pub file: PathBuf,
    pub line: usize,
    pub message: String,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}: {}", self.file.display(), self.line, self.message)
    }
}

impl std::error::Error for Error {}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Word(String),
    Str(String),
    Re(String),
    Sym(&'static str),
}

#[derive(Debug, Clone)]
struct Token {
    tok: Tok,
    line: usize,
}

// Longest first, so that `]->` is not read as `]` then `->`.
const SYMBOLS: [&str; 32] = [
    "]=>", "]->", "==>", "-[", "->", "=[", "<>", "><", "<<", ">>", ":<", ":>", "<=", ">=", "{", "}", "[", "]", "(", ")", ";",
    ",", ":", "|", "=", "<", ">", "!", "^", "*", ".", "@",
];

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '-' | '$' | '\'')
}

fn lex(src: &str, file: &Path) -> Result<Vec<Token>, Error> {
    let error = |line: usize, message: String| Error { file: file.to_path_buf(), line, message };
    let chars: Vec<char> = src.chars().collect();
    let mut tokens = Vec::new();
    let mut line = 1;
    let mut i = 0;

    while i < chars.len() {
        let c = chars[i];

        if c == '\n' {
            line += 1;
            i += 1;
        } else if c.is_whitespace() {
            i += 1;
        } else if c == '%' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
        } else if c == '"' {
            let (text, end) = read_string(&chars, i).ok_or_else(|| error(line, "unterminated string".into()))?;
            tokens.push(Token { tok: Tok::Str(unescape(&text)), line });
            i = end;
        } else if is_word_char(c) && c != '-' {
            let start = i;
            // A `-` ends the word when it starts an arrow: `H-> N`, `C2-[subj]->D2`.
            while i < chars.len() && is_word_char(chars[i]) && !(chars[i] == '-' && matches!(chars.get(i + 1), Some('[' | '>'))) {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();

            if word == "re" && chars.get(i) == Some(&'"') {
                let (text, end) = read_string(&chars, i).ok_or_else(|| error(line, "unterminated regex".into()))?;
                tokens.push(Token { tok: Tok::Re(text), line });
                i = end;
            } else {
                tokens.push(Token { tok: Tok::Word(word), line });
            }
        } else {
            let rest: String = chars[i..chars.len().min(i + 3)].iter().collect();
            let sym = SYMBOLS
                .iter()
                .find(|s| rest.starts_with(**s))
                .ok_or_else(|| error(line, format!("unexpected character {c:?}")))?;
            tokens.push(Token { tok: Tok::Sym(sym), line });
            i += sym.chars().count();
        }
    }
    Ok(tokens)
}

/// Read the string opening at `chars[start]`; return its raw text and the index after it.
fn read_string(chars: &[char], start: usize) -> Option<(String, usize)> {
    let mut i = start + 1;
    while i < chars.len() && chars[i] != '"' {
        if chars[i] == '\\' {
            i += 1;
        }
        i += 1;
    }
    (i < chars.len()).then(|| (chars[start + 1..i].iter().collect(), i + 1))
}

fn unescape(raw: &str) -> String {
    let mut text = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        text.push(if c == '\\' { chars.next().unwrap_or('\\') } else { c });
    }
    text
}

/// Parse a `.grs` file, inlining its `include`s (paths relative to the including file).
pub fn parse_file(path: &Path) -> Result<Vec<Item>, Error> {
    let src = std::fs::read_to_string(path)
        .map_err(|e| Error { file: path.to_path_buf(), line: 0, message: e.to_string() })?;
    parse_str(&src, path)
}

/// Parse GRS source; `path` names it in errors and anchors its `include`s.
pub fn parse_str(src: &str, path: &Path) -> Result<Vec<Item>, Error> {
    let tokens = lex(src, path)?;
    let mut parser = Parser { tokens, pos: 0, file: path.to_path_buf() };

    let items = parser.items()?;
    if parser.pos < parser.tokens.len() {
        return parser.fail("unexpected `}`");
    }
    Ok(items)
}

/// Parse a strategy expression such as `Seq(Onf(eud_to_ud), Onf(idioms))`.
pub fn parse_strategy(src: &str) -> Result<Strat, Error> {
    let path = Path::new("<strategy>");
    let mut parser = Parser { tokens: lex(src, path)?, pos: 0, file: path.to_path_buf() };

    let strat = parser.strat()?;
    if parser.pos < parser.tokens.len() {
        return parser.fail("unexpected text after the strategy");
    }
    Ok(strat)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    file: PathBuf,
}

impl Parser {
    fn fail<T>(&self, message: &str) -> Result<T, Error> {
        let line = self.tokens.get(self.pos).or(self.tokens.last()).map_or(0, |t| t.line);
        Err(Error { file: self.file.clone(), line, message: message.to_string() })
    }

    fn peek_at(&self, offset: usize) -> Option<&Tok> {
        self.tokens.get(self.pos + offset).map(|t| &t.tok)
    }

    fn peek(&self) -> Option<&Tok> {
        self.peek_at(0)
    }

    fn is_sym(&self, sym: &str) -> bool {
        matches!(self.peek(), Some(Tok::Sym(s)) if *s == sym)
    }

    fn eat(&mut self, sym: &str) -> bool {
        let found = self.is_sym(sym);
        if found {
            self.pos += 1;
        }
        found
    }

    fn expect(&mut self, sym: &str) -> Result<(), Error> {
        if self.eat(sym) { Ok(()) } else { self.fail(&format!("expected `{sym}`")) }
    }

    fn word(&mut self) -> Result<String, Error> {
        match self.peek() {
            Some(Tok::Word(w)) => {
                let w = w.clone();
                self.pos += 1;
                Ok(w)
            }
            _ => self.fail("expected a name"),
        }
    }

    /// A node id, or `*` for an anonymous node.
    fn node(&mut self) -> Result<String, Error> {
        if self.eat("*") { Ok("*".into()) } else { self.word() }
    }

    /// Items up to the end of input or a closing `}` (not consumed).
    fn items(&mut self) -> Result<Vec<Item>, Error> {
        let mut items = Vec::new();

        while let Some(tok) = self.peek() {
            let keyword = match tok {
                Tok::Sym("}") => break,
                Tok::Sym(";") => {
                    self.pos += 1;
                    continue;
                }
                Tok::Word(w) => w.clone(),
                _ => return self.fail("expected `include`, `package`, `rule` or `strat`"),
            };
            self.pos += 1;

            match keyword.as_str() {
                "include" => {
                    let Some(Tok::Str(rel)) = self.peek().cloned() else {
                        return self.fail("expected the included file's path");
                    };
                    self.pos += 1;
                    let dir = self.file.parent().unwrap_or(Path::new(""));
                    items.extend(parse_file(&dir.join(rel))?);
                }
                "package" => {
                    let name = self.word()?;
                    self.expect("{")?;
                    let inner = self.items()?;
                    self.expect("}")?;
                    items.push(Item::Package { name, items: inner });
                }
                "rule" => items.push(Item::Rule(self.rule()?)),
                "strat" => {
                    let name = self.word()?;
                    self.expect("{")?;
                    let body = self.strat()?;
                    self.expect("}")?;
                    items.push(Item::Strat { name, body });
                }
                _ => {
                    self.pos -= 1;
                    return self.fail(&format!("unsupported declaration `{keyword}`"));
                }
            }
        }
        Ok(items)
    }

    fn strat(&mut self) -> Result<Strat, Error> {
        let name = self.word()?;

        match name.as_str() {
            "Empty" => Ok(Strat::Empty),
            "Seq" | "Alt" => {
                self.expect("(")?;
                let mut list = Vec::new();
                while !self.eat(")") {
                    list.push(self.strat()?);
                    if !self.eat(",") {
                        self.expect(")")?;
                        break;
                    }
                }
                Ok(if name == "Seq" { Strat::Seq(list) } else { Strat::Alt(list) })
            }
            "Onf" | "Iter" | "Pick" | "Try" => {
                self.expect("(")?;
                let inner = Box::new(self.strat()?);
                self.expect(")")?;
                Ok(match name.as_str() {
                    "Onf" => Strat::Onf(inner),
                    "Iter" => Strat::Iter(inner),
                    "Pick" => Strat::Pick(inner),
                    _ => Strat::Try(inner),
                })
            }
            _ => {
                let mut path = name;
                while self.eat(".") {
                    path.push('.');
                    path.push_str(&self.word()?);
                }
                Ok(Strat::Ref(path))
            }
        }
    }

    fn rule(&mut self) -> Result<Rule, Error> {
        let name = self.word()?;
        let mut rule = Rule { name, pattern: Vec::new(), withouts: Vec::new(), commands: Vec::new() };
        self.expect("{")?;

        while !self.eat("}") {
            let section = self.word()?;
            self.expect("{")?;
            match section.as_str() {
                "pattern" => rule.pattern.extend(self.clauses()?),
                "without" => rule.withouts.push(self.clauses()?),
                "commands" => rule.commands = self.commands()?,
                _ => {
                    self.pos -= 2;
                    return self.fail(&format!("unsupported rule section `{section}`"));
                }
            }
            self.expect("}")?;
        }
        Ok(rule)
    }

    fn clauses(&mut self) -> Result<Vec<Clause>, Error> {
        let mut clauses = Vec::new();

        while !self.is_sym("}") {
            if self.eat(";") {
                continue;
            }
            clauses.push(self.clause()?);
        }
        Ok(clauses)
    }

    fn clause(&mut self) -> Result<Clause, Error> {
        if matches!(self.peek_at(1), Some(Tok::Sym(":"))) {
            let id = self.word()?;
            self.pos += 1;
            return self.edge(Some(id));
        }
        if matches!(self.peek_at(1), Some(Tok::Sym("-[" | "->"))) {
            return self.edge(None);
        }

        let id = self.word()?;
        let order = |s: &str| match s {
            "<" => Some(OrderOp::Next),
            "<<" => Some(OrderOp::Before),
            ">" => Some(OrderOp::Prev),
            ">>" => Some(OrderOp::After),
            "><" => Some(OrderOp::Crosses),
            _ => None,
        };

        match self.peek() {
            Some(Tok::Sym("[")) => {
                self.pos += 1;
                let feats = self.feat_tests("]")?;
                Ok(Clause::Node { id, feats })
            }
            Some(Tok::Sym(".")) => {
                self.pos += 1;
                let left = FeatRef { item: id, feat: self.word()? };
                if matches!(self.peek(), Some(Tok::Sym(";" | "}"))) {
                    // `X.f` alone: X has feature f.
                    return Ok(Clause::Node { id: left.item, feats: vec![FeatTest { name: left.feat, test: Test::Present }] });
                }
                let op = self.cmp_op()?;
                let right = self.operand()?;
                Ok(Clause::Compare { left, op, right })
            }
            Some(Tok::Sym(s)) if order(s).is_some() => {
                let op = order(s).unwrap();
                self.pos += 1;
                Ok(Clause::Order { left: id, op, right: self.word()? })
            }
            Some(Tok::Sym(";" | "}")) => Ok(Clause::Node { id, feats: Vec::new() }),
            _ => self.fail("expected a node, edge, order or comparison clause"),
        }
    }

    fn edge(&mut self, id: Option<String>) -> Result<Clause, Error> {
        let src = self.node()?;
        let label = if self.eat("->") {
            EdgeSpec::Any
        } else {
            self.expect("-[")?;
            self.edge_spec("]->")?
        };
        let tgt = self.node()?;
        Ok(Clause::Edge { id, src, tgt, label })
    }

    /// The label filter between `-[` or `=[` and `close`, which this consumes.
    fn edge_spec(&mut self, close: &str) -> Result<EdgeSpec, Error> {
        let negated = self.eat("^");

        let end = self.tokens[self.pos..]
            .iter()
            .position(|t| matches!(t.tok, Tok::Sym(s) if s == close))
            .map_or(self.tokens.len(), |n| self.pos + n);
        let has_feats = self.tokens[self.pos..end]
            .iter()
            .any(|t| matches!(t.tok, Tok::Sym("=" | "<>" | "!")));

        if has_feats && !negated {
            return Ok(EdgeSpec::Feats(self.feat_tests(close)?));
        }

        let mut labels = vec![self.label()?];
        while self.eat("|") {
            labels.push(self.label()?);
        }
        self.expect(close)?;
        Ok(EdgeSpec::Labels { negated, labels })
    }

    /// A label or plain value, which may contain `:` and `@` (`comp:obj@agent`).
    fn label(&mut self) -> Result<String, Error> {
        if let Some(Tok::Str(s)) = self.peek() {
            let s = s.clone();
            self.pos += 1;
            return Ok(s);
        }

        let mut label = self.word()?;
        while let Some(Tok::Sym(sep @ (":" | "@"))) = self.peek() {
            label.push_str(sep);
            self.pos += 1;
            if let Some(Tok::Sym("@")) = self.peek() {
                continue;
            }
            label.push_str(&self.word()?);
        }
        Ok(label)
    }

    /// Comma-separated feature tests up to `close`, which this consumes.
    fn feat_tests(&mut self, close: &str) -> Result<Vec<FeatTest>, Error> {
        let mut tests = Vec::new();

        while !self.eat(close) {
            if self.eat("!") {
                tests.push(FeatTest { name: self.word()?, test: Test::Absent });
            } else {
                let name = self.word()?;
                let test = if self.eat("=") {
                    self.values().map(|v| v.map_or(Test::Present, Test::In))?
                } else if self.eat("<>") {
                    self.values().map(|v| v.map_or(Test::Absent, Test::NotIn))?
                } else {
                    Test::Present
                };
                tests.push(FeatTest { name, test });
            }

            if !self.eat(",") {
                self.expect(close)?;
                break;
            }
        }
        Ok(tests)
    }

    /// `a|b|c`; `None` for the wildcard `*`.
    fn values(&mut self) -> Result<Option<Vec<Value>>, Error> {
        if self.eat("*") {
            return Ok(None);
        }

        let mut values = vec![self.value()?];
        while self.eat("|") {
            values.push(self.value()?);
        }
        Ok(Some(values))
    }

    fn value(&mut self) -> Result<Value, Error> {
        if let Some(Tok::Re(re)) = self.peek() {
            let re = re.clone();
            self.pos += 1;
            return Ok(Value::Regex(re));
        }
        Ok(Value::Text(self.label()?))
    }

    fn operand(&mut self) -> Result<Operand, Error> {
        if matches!(self.peek(), Some(Tok::Word(_))) && matches!(self.peek_at(1), Some(Tok::Sym("."))) {
            let item = self.word()?;
            self.pos += 1;
            return Ok(Operand::Feat(FeatRef { item, feat: self.word()? }));
        }
        Ok(Operand::Value(self.value()?))
    }

    fn cmp_op(&mut self) -> Result<CmpOp, Error> {
        let op = match self.peek() {
            Some(Tok::Sym("=")) => CmpOp::Eq,
            Some(Tok::Sym("<>")) => CmpOp::Ne,
            Some(Tok::Sym("<")) => CmpOp::Lt,
            Some(Tok::Sym(">")) => CmpOp::Gt,
            Some(Tok::Sym("<=")) => CmpOp::Le,
            Some(Tok::Sym(">=")) => CmpOp::Ge,
            _ => return self.fail("expected a comparison operator"),
        };
        self.pos += 1;
        Ok(op)
    }

    fn feat_ref(&mut self) -> Result<FeatRef, Error> {
        let item = self.word()?;
        self.expect(".")?;
        Ok(FeatRef { item, feat: self.word()? })
    }

    fn commands(&mut self) -> Result<Vec<Command>, Error> {
        let mut commands = Vec::new();

        while !self.is_sym("}") {
            if self.eat(";") {
                continue;
            }
            commands.push(self.command()?);
        }
        Ok(commands)
    }

    fn command(&mut self) -> Result<Command, Error> {
        if matches!(self.peek_at(1), Some(Tok::Sym("."))) {
            let target = self.feat_ref()?;
            self.expect("=")?;
            return Ok(Command::SetFeat { target, value: self.operand()? });
        }

        let keyword = self.word()?;
        match keyword.as_str() {
            "del_edge" => Ok(Command::DelEdge(self.word()?)),
            "del_node" => Ok(Command::DelNode(self.word()?)),
            "del_feat" => Ok(Command::DelFeat(self.feat_ref()?)),
            "add_edge" => {
                let id = if matches!(self.peek_at(1), Some(Tok::Sym(":"))) {
                    let id = self.word()?;
                    self.pos += 1;
                    Some(id)
                } else {
                    None
                };
                let src = self.word()?;
                let label = if self.eat("->") {
                    AddLabel::Unset
                } else {
                    self.expect("-[")?;
                    self.add_label()?
                };
                let tgt = self.word()?;
                Ok(Command::AddEdge { id, src, tgt, label })
            }
            "add_node" => {
                let id = self.word()?;
                let anchor = if self.eat(":<") {
                    Some((self.word()?, true))
                } else if self.eat(":>") {
                    Some((self.word()?, false))
                } else {
                    None
                };
                Ok(Command::AddNode { id, anchor })
            }
            "shift" | "shift_in" | "shift_out" => {
                let kind = match keyword.as_str() {
                    "shift" => ShiftKind::Both,
                    "shift_in" => ShiftKind::In,
                    _ => ShiftKind::Out,
                };
                let src = self.word()?;
                let filter = if self.eat("==>") {
                    None
                } else {
                    self.expect("=[")?;
                    Some(self.edge_spec("]=>")?)
                };
                Ok(Command::Shift { kind, src, tgt: self.word()?, filter })
            }
            "append_feats" => {
                let src = self.word()?;
                let filter = if self.eat("==>") {
                    None
                } else {
                    self.expect("=[")?;
                    let value = self.value()?;
                    self.expect("]=>")?;
                    Some(value)
                };
                Ok(Command::AppendFeats { src, tgt: self.word()?, filter })
            }
            _ => {
                self.pos -= 1;
                self.fail(&format!("unsupported command `{keyword}`"))
            }
        }
    }

    /// The label of `add_edge`, after `-[` up to and including `]->`.
    fn add_label(&mut self) -> Result<AddLabel, Error> {
        if !matches!(self.peek_at(1), Some(Tok::Sym("="))) {
            let label = self.label()?;
            self.expect("]->")?;
            return Ok(AddLabel::Atomic(label));
        }

        let mut feats = Vec::new();
        loop {
            let name = self.word()?;
            self.expect("=")?;
            feats.push((name, self.operand()?));
            if !self.eat(",") {
                break;
            }
        }
        self.expect("]->")?;
        Ok(AddLabel::Feats(feats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(src: &str) -> Vec<Item> {
        parse_str(src, Path::new("test.grs")).unwrap()
    }

    fn only_rule(src: &str) -> Rule {
        match parse(src).remove(0) {
            Item::Rule(rule) => rule,
            other => panic!("not a rule: {other:?}"),
        }
    }

    fn text(s: &str) -> Value {
        Value::Text(s.into())
    }

    #[test]
    fn edges_nodes_and_labels() {
        let rule = only_rule(
            "rule r { pattern { e:H -[1=csubj|nsubj, 2=pass, !REV]-> D; H -[expl:subj]-> *; C2-[^conj:coord@emb|punct]->D2;\
             H[upos <> NOUN|PRON, !Idiom, ExtPos]; H-> N } }",
        );
        let feats = |src: &str, tgt: &str, label| Clause::Edge { id: None, src: src.into(), tgt: tgt.into(), label };

        assert_eq!(
            rule.pattern,
            vec![
                Clause::Edge {
                    id: Some("e".into()),
                    src: "H".into(),
                    tgt: "D".into(),
                    label: EdgeSpec::Feats(vec![
                        FeatTest { name: "1".into(), test: Test::In(vec![text("csubj"), text("nsubj")]) },
                        FeatTest { name: "2".into(), test: Test::In(vec![text("pass")]) },
                        FeatTest { name: "REV".into(), test: Test::Absent },
                    ]),
                },
                feats("H", "*", EdgeSpec::Labels { negated: false, labels: vec!["expl:subj".into()] }),
                feats(
                    "C2",
                    "D2",
                    EdgeSpec::Labels { negated: true, labels: vec!["conj:coord@emb".into(), "punct".into()] }
                ),
                Clause::Node {
                    id: "H".into(),
                    feats: vec![
                        FeatTest { name: "upos".into(), test: Test::NotIn(vec![text("NOUN"), text("PRON")]) },
                        FeatTest { name: "Idiom".into(), test: Test::Absent },
                        FeatTest { name: "ExtPos".into(), test: Test::Present },
                    ],
                },
                feats("H", "N", EdgeSpec::Any),
            ]
        );
    }

    #[test]
    fn withouts_orders_and_comparisons() {
        let rule = only_rule(
            r#"rule r { pattern { e:H -[level=*]-> F } without { f.level < e.level; F << F1 } without { e.label = re"KEEP.*"; N.lemma = ")"; D.upos <> N.upos } commands {} }"#,
        );
        let feat = |item: &str, feat: &str| FeatRef { item: item.into(), feat: feat.into() };

        assert_eq!(
            rule.pattern,
            vec![Clause::Edge {
                id: Some("e".into()),
                src: "H".into(),
                tgt: "F".into(),
                label: EdgeSpec::Feats(vec![FeatTest { name: "level".into(), test: Test::Present }]),
            }]
        );
        assert_eq!(
            rule.withouts,
            vec![
                vec![
                    Clause::Compare { left: feat("f", "level"), op: CmpOp::Lt, right: Operand::Feat(feat("e", "level")) },
                    Clause::Order { left: "F".into(), op: OrderOp::Before, right: "F1".into() },
                ],
                vec![
                    Clause::Compare {
                        left: feat("e", "label"),
                        op: CmpOp::Eq,
                        right: Operand::Value(Value::Regex("KEEP.*".into())),
                    },
                    Clause::Compare { left: feat("N", "lemma"), op: CmpOp::Eq, right: Operand::Value(text(")")) },
                    Clause::Compare { left: feat("D", "upos"), op: CmpOp::Ne, right: Operand::Feat(feat("N", "upos")) },
                ],
            ]
        );
    }

    #[test]
    fn commands() {
        let rule = only_rule(
            r#"rule r { pattern { H } commands {
                 add_edge f: FUNCT -> H; f.label = e.label; add_edge H -[comp:obj@agent]-> D;
                 add_edge H -[1=comp,2=aux,deep=e.2]-> N; del_edge e; e.level=10;
                 shift_in H =[^IDIOM|TITLE]=> F; shift_out H =[1=aux|case,!deep]=> F; shift N ==> H;
                 add_node I :< H; append_feats H =[re"Coconstruct\|Backchannel"]=> I; del_feat H.ExtPos; del_node N;
               } }"#,
        );
        let feat = |item: &str, feat: &str| FeatRef { item: item.into(), feat: feat.into() };

        assert_eq!(
            rule.commands,
            vec![
                Command::AddEdge { id: Some("f".into()), src: "FUNCT".into(), tgt: "H".into(), label: AddLabel::Unset },
                Command::SetFeat { target: feat("f", "label"), value: Operand::Feat(feat("e", "label")) },
                Command::AddEdge {
                    id: None,
                    src: "H".into(),
                    tgt: "D".into(),
                    label: AddLabel::Atomic("comp:obj@agent".into()),
                },
                Command::AddEdge {
                    id: None,
                    src: "H".into(),
                    tgt: "N".into(),
                    label: AddLabel::Feats(vec![
                        ("1".into(), Operand::Value(text("comp"))),
                        ("2".into(), Operand::Value(text("aux"))),
                        ("deep".into(), Operand::Feat(feat("e", "2"))),
                    ]),
                },
                Command::DelEdge("e".into()),
                Command::SetFeat { target: feat("e", "level"), value: Operand::Value(text("10")) },
                Command::Shift {
                    kind: ShiftKind::In,
                    src: "H".into(),
                    tgt: "F".into(),
                    filter: Some(EdgeSpec::Labels { negated: true, labels: vec!["IDIOM".into(), "TITLE".into()] }),
                },
                Command::Shift {
                    kind: ShiftKind::Out,
                    src: "H".into(),
                    tgt: "F".into(),
                    filter: Some(EdgeSpec::Feats(vec![
                        FeatTest { name: "1".into(), test: Test::In(vec![text("aux"), text("case")]) },
                        FeatTest { name: "deep".into(), test: Test::Absent },
                    ])),
                },
                Command::Shift { kind: ShiftKind::Both, src: "N".into(), tgt: "H".into(), filter: None },
                Command::AddNode { id: "I".into(), anchor: Some(("H".into(), true)) },
                Command::AppendFeats {
                    src: "H".into(),
                    tgt: "I".into(),
                    filter: Some(Value::Regex(r"Coconstruct\|Backchannel".into())),
                },
                Command::DelFeat(feat("H", "ExtPos")),
                Command::DelNode("N".into()),
            ]
        );
    }

    #[test]
    fn packages_and_strategies() {
        let items = parse(
            "% comment\nstrat main { Seq ( Onf (a), p.s, Iter(Empty), ) }\npackage p { strat s { Onf(r) } rule r { pattern { N } } }",
        );
        let onf = |s: Strat| Strat::Onf(Box::new(s));

        assert_eq!(
            items[0],
            Item::Strat {
                name: "main".into(),
                body: Strat::Seq(vec![onf(Strat::Ref("a".into())), Strat::Ref("p.s".into()), Strat::Iter(Box::new(Strat::Empty))]),
            }
        );
        let Item::Package { name, items } = &items[1] else { panic!("not a package") };
        assert_eq!((name.as_str(), items.len()), ("p", 2));
    }

    #[test]
    fn errors_name_the_line() {
        let error = parse_str("rule r {\n pattern { N }\n commands { frobnicate N }\n}", Path::new("x.grs")).unwrap_err();
        assert_eq!((error.line, error.message.as_str()), (3, "unsupported command `frobnicate`"));
    }

    fn count(items: &[Item]) -> (usize, usize, usize) {
        items.iter().fold((0, 0, 0), |(r, p, s), item| match item {
            Item::Rule(_) => (r + 1, p, s),
            Item::Strat { .. } => (r, p, s + 1),
            Item::Package { items, .. } => {
                let (ri, pi, si) = count(items);
                (r + ri, p + pi + 1, s + si)
            }
        })
    }

    /// The official rules, fetched into `reference/sud/conversions` (skipped when absent).
    #[test]
    fn parses_the_universal_conversion_rules() {
        let grs = Path::new(env!("CARGO_MANIFEST_DIR")).join("reference/sud/conversions/grs");
        if !grs.exists() {
            eprintln!("skipped: {} is missing", grs.display());
            return;
        }

        // UD_to_SUD includes irregular_expr; SUD_to_UD also includes UD_flatten_idioms.
        let ud_to_sud = parse_file(&grs.join("UD_to_SUD.grs")).unwrap();
        let sud_to_ud = parse_file(&grs.join("SUD_to_UD.grs")).unwrap();

        assert_eq!(count(&ud_to_sud), (109 + 20, 18 + 5, 2 + 2));
        assert_eq!(count(&sud_to_ud), (123 + 20 + 8, 19 + 5 + 2, 1 + 2 + 2));
    }
}
