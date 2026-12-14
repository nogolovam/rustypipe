//! Syntax tree of a Grew graph rewriting system (the subset the conversion rules use).

#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Package { name: String, items: Vec<Item> },
    Rule(Rule),
    Strat { name: String, body: Strat },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Strat {
    /// A rule, package or strategy, by its dotted path.
    Ref(String),
    Seq(Vec<Strat>),
    Alt(Vec<Strat>),
    Onf(Box<Strat>),
    Iter(Box<Strat>),
    Pick(Box<Strat>),
    Try(Box<Strat>),
    Empty,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Rule {
    pub name: String,
    pub pattern: Vec<Clause>,
    pub withouts: Vec<Vec<Clause>>,
    pub commands: Vec<Command>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Clause {
    Node { id: String, feats: Vec<FeatTest> },
    /// `src` and `tgt` are node ids, or `*` for an anonymous node.
    Edge { id: Option<String>, src: String, tgt: String, label: EdgeSpec },
    /// `left` and `right` are node ids, or edge ids (`e >< f`, `B << f`).
    Order { left: String, op: OrderOp, right: String },
    Compare { left: FeatRef, op: CmpOp, right: Operand },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OrderOp {
    /// `<`: immediately before.
    Next,
    /// `<<`: anywhere before.
    Before,
    /// `>`: immediately after.
    Prev,
    /// `>>`: anywhere after.
    After,
    /// `><`: two edges cross.
    Crosses,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
}

#[derive(Debug, Clone, PartialEq)]
pub enum EdgeSpec {
    /// `->`: any label.
    Any,
    /// `-[a|b]->`, or with `negated`, `-[^a|b]->`.
    Labels { negated: bool, labels: Vec<String> },
    /// `-[1=comp, !deep]->`: tests on the label's features.
    Feats(Vec<FeatTest>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct FeatTest {
    pub name: String,
    pub test: Test,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Test {
    Present,
    Absent,
    In(Vec<Value>),
    NotIn(Vec<Value>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Text(String),
    /// A regex in Grew's (OCaml `Str`) syntax, as written.
    Regex(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct FeatRef {
    pub item: String,
    pub feat: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Operand {
    Value(Value),
    Feat(FeatRef),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    DelEdge(String),
    /// `id` names the new edge, for later commands of the same rule.
    AddEdge { id: Option<String>, src: String, tgt: String, label: AddLabel },
    DelNode(String),
    /// `add_node N :< H` places N immediately before H (`before`), `:>` immediately after.
    AddNode { id: String, anchor: Option<(String, bool)> },
    SetFeat { target: FeatRef, value: Operand },
    DelFeat(FeatRef),
    /// `kind` is `shift`, `shift_in` or `shift_out`; `None` filter is `==>`.
    Shift { kind: ShiftKind, src: String, tgt: String, filter: Option<EdgeSpec> },
    AppendFeats { src: String, tgt: String, filter: Option<Value> },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ShiftKind {
    Both,
    In,
    Out,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AddLabel {
    /// None: `add_edge f: A -> B`, the label set by a later `f.label = ...`.
    Unset,
    Atomic(String),
    Feats(Vec<(String, Operand)>),
}
