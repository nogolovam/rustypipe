//! Rule application with Grew's semantics: compiled rules, the matcher and the strategies.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use regex::Regex;

use super::ast::{self, AddLabel, Clause, CmpOp, Command, EdgeSpec, Item, Operand, OrderOp, ShiftKind, Strat, Test, Value};
use super::graph::{Graph, Label, MISC_PREFIX, Node};
use crate::conllu::Sentence;

/// Grew's bound on the rule applications of one `Onf`.
const MAX_STEPS: usize = 10_000;

const UNBOUND: usize = usize::MAX;

/// Node features that `append_feats` does not copy.
const CORE: [&str; 6] = ["form", "lemma", "upos", "xpos", "textform", "wordform"];

/// A graph rewriting system compiled for one strategy.
pub struct Grs {
    rules: Vec<CRule>,
    names: Vec<String>,
    hits: Vec<AtomicUsize>,
    strat: CStrat,
}

enum CStrat {
    Rule(usize),
    /// One step of a package: its rules in the order they are tried.
    Package(Vec<usize>),
    Seq(Vec<CStrat>),
    Onf(Box<CStrat>),
}

impl Grs {
    /// Compile `strat`, resolving its names among the top-level `items`.
    pub fn new(items: &[Item], strat: &Strat) -> Result<Grs, String> {
        let mut compiler = Compiler { rules: Vec::new(), names: Vec::new(), compiled: HashMap::new() };
        let strat = compiler.strat(strat, &Scope(vec![items]))?;
        let hits = compiler.rules.iter().map(|_| AtomicUsize::new(0)).collect();
        Ok(Grs { rules: compiler.rules, names: compiler.names, hits, strat })
    }

    /// Rewrite every sentence on `threads` threads; return the CoNLL-U output in input order.
    pub fn transform(&self, sentences: &[Sentence], threads: usize) -> Result<String, String> {
        const CHUNK: usize = 32;
        let chunks: Vec<&[Sentence]> = sentences.chunks(CHUNK).collect();
        let next = AtomicUsize::new(0);
        let outputs = Mutex::new(vec![String::new(); chunks.len()]);

        let work = || -> Result<(), String> {
            loop {
                let c = next.fetch_add(1, Ordering::Relaxed);
                let Some(chunk) = chunks.get(c) else { return Ok(()) };

                let mut text = String::new();
                for (i, sentence) in chunk.iter().enumerate() {
                    let mut graph = Graph::from_sentence(sentence)?;
                    self.rewrite(&mut graph).map_err(|e| format!("sentence {}: {e}", c * CHUNK + i + 1))?;
                    graph.write(&mut text);
                }
                outputs.lock().unwrap()[c] = text;
            }
        };

        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads.max(1)).map(|_| scope.spawn(work)).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect::<Result<(), String>>()
        })?;
        Ok(outputs.into_inner().unwrap().concat())
    }

    /// How often each rule applied so far, by name.
    pub fn hits(&self) -> impl Iterator<Item = (&str, usize)> {
        self.names.iter().zip(&self.hits).map(|(n, h)| (n.as_str(), h.load(Ordering::Relaxed)))
    }

    /// Rewrite the graph with the strategy.
    pub fn rewrite(&self, graph: &mut Graph) -> Result<(), String> {
        self.run(&self.strat, graph).map(|_| ())
    }

    /// Run a strategy; return whether a step applied (for `Onf`).
    fn run(&self, strat: &CStrat, graph: &mut Graph) -> Result<bool, String> {
        match strat {
            CStrat::Rule(i) => self.apply(*i, graph),
            CStrat::Package(rules) => {
                for &i in rules {
                    if self.apply(i, graph)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            CStrat::Seq(list) => {
                for s in list {
                    self.run(s, graph)?;
                }
                Ok(true)
            }
            CStrat::Onf(step) => {
                for _ in 0..MAX_STEPS {
                    if !self.run(step, graph)? {
                        return Ok(true);
                    }
                }
                Err(format!("more than {MAX_STEPS} rewriting steps"))
            }
        }
    }

    fn apply(&self, rule: usize, graph: &mut Graph) -> Result<bool, String> {
        let applied = self.rules[rule].apply(graph)?;
        if applied {
            self.hits[rule].fetch_add(1, Ordering::Relaxed);
        }
        Ok(applied)
    }
}

// ---------------------------------------------------------------------------------------------
// Compilation

/// The item lists enclosing a declaration, outermost first.
#[derive(Clone)]
struct Scope<'a>(Vec<&'a [Item]>);

fn item_name(item: &Item) -> &str {
    match item {
        Item::Package { name, .. } | Item::Strat { name, .. } => name,
        Item::Rule(rule) => &rule.name,
    }
}

impl<'a> Scope<'a> {
    /// Find a dotted name from the innermost scope outwards; return it with the scope that holds it.
    fn resolve(&self, path: &str) -> Option<(&'a Item, Scope<'a>)> {
        let mut segments = path.split('.');
        let first = segments.next()?;

        for depth in (0..self.0.len()).rev() {
            let Some(mut item) = self.0[depth].iter().find(|i| item_name(i) == first) else { continue };
            let mut scope = Scope(self.0[..=depth].to_vec());

            for segment in segments {
                let Item::Package { items, .. } = item else { return None };
                scope.0.push(items);
                item = items.iter().find(|i| item_name(i) == segment)?;
            }
            return Some((item, scope));
        }
        None
    }
}

struct Compiler {
    rules: Vec<CRule>,
    names: Vec<String>,
    /// Rule index by the address of its syntax tree, so that each rule is compiled once.
    compiled: HashMap<usize, usize>,
}

impl Compiler {
    fn strat(&mut self, strat: &Strat, scope: &Scope) -> Result<CStrat, String> {
        match strat {
            Strat::Seq(list) => Ok(CStrat::Seq(list.iter().map(|s| self.strat(s, scope)).collect::<Result<_, _>>()?)),
            Strat::Onf(step) => match self.strat(step, scope)? {
                step @ (CStrat::Rule(_) | CStrat::Package(_)) => Ok(CStrat::Onf(Box::new(step))),
                _ => Err("unsupported strategy: Onf of a composite strategy".into()),
            },
            Strat::Ref(path) => {
                let (item, found) = scope.resolve(path).ok_or(format!("unknown strategy, package or rule `{path}`"))?;
                match item {
                    Item::Rule(rule) => Ok(CStrat::Rule(self.rule(rule, path)?)),
                    Item::Strat { body, .. } => self.strat(body, &found),
                    Item::Package { items, .. } => {
                        let rules = items.iter().rev().filter_map(|i| if let Item::Rule(r) = i { Some(r) } else { None });
                        Ok(CStrat::Package(rules.map(|r| self.rule(r, &format!("{path}.{}", r.name))).collect::<Result<_, _>>()?))
                    }
                }
            }
            _ => Err(format!("unsupported strategy {strat:?}")),
        }
    }

    fn rule(&mut self, rule: &ast::Rule, name: &str) -> Result<usize, String> {
        let key = rule as *const ast::Rule as usize;
        if let Some(&i) = self.compiled.get(&key) {
            return Ok(i);
        }

        let compiled = CRule::compile(rule).map_err(|e| format!("rule `{}`: {e}", rule.name))?;
        self.rules.push(compiled);
        self.names.push(name.to_string());
        self.compiled.insert(key, self.rules.len() - 1);
        Ok(self.rules.len() - 1)
    }
}

#[derive(Clone)]
enum CValue {
    Text(String),
    Regex(Regex),
}

impl CValue {
    fn new(value: &Value) -> Result<CValue, String> {
        match value {
            Value::Text(t) => Ok(CValue::Text(t.clone())),
            Value::Regex(r) => str_regex(r).map(CValue::Regex),
        }
    }

    fn matches(&self, text: &str) -> bool {
        match self {
            CValue::Text(t) => t == text,
            CValue::Regex(r) => r.is_match(text),
        }
    }
}

/// Translate a regex in OCaml `Str` syntax (`\|`, `\(`, `\)`), anchored on both ends.
fn str_regex(re: &str) -> Result<Regex, String> {
    let mut out = String::from("^(?:");
    let mut chars = re.chars();

    while let Some(c) = chars.next() {
        match c {
            '\\' => match chars.next() {
                Some(c @ ('|' | '(' | ')')) => out.push(c),
                Some(c) => out.push_str(&regex::escape(&c.to_string())),
                None => return Err(format!("regex ends with `\\`: {re:?}")),
            },
            '(' | ')' | '|' | '{' | '}' => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push_str(")$");
    Regex::new(&out).map_err(|e| e.to_string())
}

#[derive(Clone)]
enum CTest {
    Present(String),
    Absent(String),
    In(String, Vec<CValue>),
    NotIn(String, Vec<CValue>),
}

impl CTest {
    fn new(test: &ast::FeatTest) -> Result<CTest, String> {
        let values = |vs: &[Value]| vs.iter().map(CValue::new).collect::<Result<Vec<_>, _>>();
        let name = test.name.clone();
        Ok(match &test.test {
            Test::Present => CTest::Present(name),
            Test::Absent => CTest::Absent(name),
            Test::In(vs) => CTest::In(name, values(vs)?),
            Test::NotIn(vs) => CTest::NotIn(name, values(vs)?),
        })
    }

    fn holds(&self, get: impl Fn(&str) -> Option<String>) -> bool {
        match self {
            CTest::Present(n) => get(n).is_some(),
            CTest::Absent(n) => get(n).is_none(),
            CTest::In(n, vs) => get(n).is_some_and(|v| vs.iter().any(|c| c.matches(&v))),
            CTest::NotIn(n, vs) => get(n).is_some_and(|v| !vs.iter().any(|c| c.matches(&v))),
        }
    }
}

fn node_holds(node: &Node, tests: &[CTest]) -> bool {
    tests.iter().all(|t| t.holds(|n| node.get(n).map(str::to_string)))
}

#[derive(Clone)]
enum CSpec {
    Any,
    Labels { negated: bool, labels: Vec<String> },
    Feats(Vec<CTest>),
}

impl CSpec {
    fn new(spec: &EdgeSpec) -> Result<CSpec, String> {
        Ok(match spec {
            EdgeSpec::Any => CSpec::Any,
            EdgeSpec::Labels { negated, labels } => CSpec::Labels { negated: *negated, labels: labels.clone() },
            EdgeSpec::Feats(tests) => CSpec::Feats(tests.iter().map(CTest::new).collect::<Result<_, _>>()?),
        })
    }

    fn matches(&self, label: &Label) -> bool {
        match self {
            CSpec::Any => true,
            CSpec::Labels { negated, labels } => {
                let text = label.to_string();
                labels.iter().any(|l| *l == text) != *negated
            }
            CSpec::Feats(tests) => tests.iter().all(|t| t.holds(|n| label.get(n).map(str::to_string))),
        }
    }
}

/// A feature of a bound node or edge (`label` is an edge's whole label).
#[derive(Clone)]
enum CRef {
    Node(usize, String),
    Edge(usize, String),
}

#[derive(Clone)]
enum COperand {
    Value(CValue),
    Ref(CRef),
}

#[derive(Clone)]
enum Check {
    Node(usize, Vec<CTest>),
    Order(usize, OrderOp, usize),
    Compare(CRef, CmpOp, COperand),
}

#[derive(Clone)]
enum Step {
    /// Bind a node to any graph node.
    Node { var: usize, tests: Vec<CTest> },
    /// Follow (or, with `bind`, bind the target through) an edge out of a bound node.
    Out { edge: Option<usize>, src: usize, tgt: usize, spec: CSpec, bind: bool, tests: Vec<CTest> },
    /// Bind the source of an edge into a bound node.
    In { edge: Option<usize>, src: usize, tgt: usize, spec: CSpec, tests: Vec<CTest> },
    Check(Check),
}

enum LabelExpr {
    Unset,
    Fixed(Label),
    Feats(Vec<(String, COperand)>),
}

enum Cmd {
    DelEdge(usize),
    AddEdge { edge: Option<usize>, src: usize, tgt: usize, label: LabelExpr },
    DelNode(usize),
    AddNode { var: usize, anchor: usize, before: bool },
    SetNode(usize, String, COperand),
    SetEdge(usize, String, COperand),
    DelNodeFeat(usize, String),
    DelEdgeFeat(usize, String),
    Shift { kind: ShiftKind, src: usize, tgt: usize, spec: Option<CSpec> },
    Append { src: usize, tgt: usize, filter: Option<Regex> },
}

struct CRule {
    pattern: Vec<Step>,
    withouts: Vec<Vec<Step>>,
    commands: Vec<Cmd>,
    named: Arc<[bool]>,
    edge_vars: usize,
}

/// Name-to-variable tables of one rule.
#[derive(Default)]
struct Vars {
    nodes: HashMap<String, usize>,
    names: Vec<String>,
    edges: HashMap<String, usize>,
    edge_count: usize,
    anonymous: usize,
}

impl Vars {
    fn node(&mut self, name: &str) -> usize {
        let name = if name == "*" {
            self.anonymous += 1;
            format!("*{}", self.anonymous)
        } else {
            name.to_string()
        };
        let next = self.names.len();
        *self.nodes.entry(name.clone()).or_insert_with(|| {
            self.names.push(name);
            next
        })
    }

    fn edge(&mut self, name: &str) -> usize {
        let next = self.edge_count;
        let var = *self.edges.entry(name.to_string()).or_insert(next);
        if var == next {
            self.edge_count += 1;
        }
        var
    }

    fn feat_ref(&self, r: &ast::FeatRef) -> Result<CRef, String> {
        if let Some(&e) = self.edges.get(&r.item) {
            Ok(CRef::Edge(e, r.feat.clone()))
        } else if let Some(&n) = self.nodes.get(&r.item) {
            Ok(CRef::Node(n, r.feat.clone()))
        } else {
            Err(format!("unknown node or edge `{}`", r.item))
        }
    }

    fn operand(&self, operand: &Operand) -> Result<COperand, String> {
        match operand {
            Operand::Value(v) => Ok(COperand::Value(CValue::new(v)?)),
            Operand::Feat(r) => Ok(COperand::Ref(self.feat_ref(r)?)),
        }
    }
}

struct EdgeClause<'a> {
    id: Option<usize>,
    src: usize,
    tgt: usize,
    spec: &'a EdgeSpec,
}

impl CRule {
    fn compile(rule: &ast::Rule) -> Result<CRule, String> {
        let mut vars = Vars::default();

        let pattern = plan(&rule.pattern, &mut vars, &[])?;
        let pattern_nodes = vars.names.len();
        let pattern_edges = vars.edges.clone();

        let mut withouts = Vec::new();
        for clauses in &rule.withouts {
            let known: Vec<usize> = (0..pattern_nodes).collect();
            withouts.push(plan(clauses, &mut vars, &known)?);

            // Names local to a `without` are not visible to the commands.
            vars.nodes.retain(|_, v| *v < pattern_nodes);
            vars.edges = pattern_edges.clone();
        }

        let commands = rule.commands.iter().map(|c| command(c, &mut vars)).collect::<Result<_, _>>()?;
        Ok(CRule { pattern, withouts, commands, named: vars.names.iter().map(|n| !n.starts_with('*')).collect(), edge_vars: vars.edge_count })
    }

    /// Apply the rule at its first match; return whether it applied.
    fn apply(&self, graph: &mut Graph) -> Result<bool, String> {
        let mut binding = Binding { nodes: vec![UNBOUND; self.named.len()], named: self.named.clone(), edges: vec![None; self.edge_vars] };
        let mut chosen = None;

        search(graph, &self.pattern, &mut binding, &mut |b| {
            let blocked = self.withouts.iter().any(|w| search(graph, w, &mut b.clone(), &mut |_| true));
            if !blocked {
                chosen = Some(b.clone());
            }
            !blocked
        });

        let Some(mut binding) = chosen else { return Ok(false) };
        for cmd in &self.commands {
            execute(cmd, graph, &mut binding)?;
        }
        Ok(true)
    }
}

/// Compile clauses into binding steps. `known` nodes are already bound (a `without`'s pattern).
fn plan(clauses: &[Clause], vars: &mut Vars, known: &[usize]) -> Result<Vec<Step>, String> {
    let mut tests: HashMap<usize, Vec<CTest>> = HashMap::new();
    let mut edges = Vec::new();
    let mut checks = Vec::new();
    let mut local = Vec::new();

    let node = |vars: &mut Vars, name: &str, local: &mut Vec<usize>| {
        let var = vars.node(name);
        if !known.contains(&var) && !local.contains(&var) {
            local.push(var);
        }
        var
    };

    for clause in clauses {
        match clause {
            Clause::Node { id, feats } => {
                let var = node(vars, id, &mut local);
                for f in feats {
                    tests.entry(var).or_default().push(CTest::new(f)?);
                }
            }
            Clause::Edge { id, src, tgt, label } => {
                let src = node(vars, src, &mut local);
                let tgt = node(vars, tgt, &mut local);
                let id = id.as_deref().map(|e| vars.edge(e));
                edges.push(EdgeClause { id, src, tgt, spec: label });
            }
            Clause::Order { left, op: OrderOp::Crosses, right } => {
                return Err(format!("unsupported edge relation `{left} >< {right}`"));
            }
            Clause::Order { left, op, right } => {
                if vars.edges.contains_key(left) || vars.edges.contains_key(right) {
                    return Err(format!("unsupported order on edges `{left}`, `{right}`"));
                }
                let left = node(vars, left, &mut local);
                let right = node(vars, right, &mut local);
                checks.push(Check::Order(left, *op, right));
            }
            Clause::Compare { .. } => {}
        }
    }
    // Comparisons last: they may name edges declared later in the clauses.
    for clause in clauses {
        if let Clause::Compare { left, op, right } = clause {
            checks.push(Check::Compare(vars.feat_ref(left)?, *op, vars.operand(right)?));
        }
    }

    let mut steps = Vec::new();
    let mut bound: Vec<usize> = known.to_vec();
    let mut done = vec![false; edges.len()];
    let mut take_tests = |var: usize| tests.remove(&var).unwrap_or_default();

    for &var in known {
        let t = take_tests(var);
        if !t.is_empty() {
            steps.push(Step::Check(Check::Node(var, t)));
        }
    }

    // Grew's order: roots by descending name, then depth first along edges, targets by descending name.
    let name = |v: usize| vars.names[v].clone();
    let mut roots: Vec<usize> = local.iter().copied().filter(|&v| !edges.iter().any(|e| e.tgt == v)).collect();
    roots.sort_by_key(|&v| Reverse(name(v)));
    let mut pending: Vec<usize> = local.clone();
    pending.sort_by_key(|&v| Reverse(name(v)));

    fn visit(
        var: usize,
        edges: &[EdgeClause],
        done: &mut [bool],
        bound: &mut Vec<usize>,
        steps: &mut Vec<Step>,
        take_tests: &mut dyn FnMut(usize) -> Vec<CTest>,
        name: &dyn Fn(usize) -> String,
    ) -> Result<(), String> {
        let mut out: Vec<usize> = (0..edges.len()).filter(|&i| !done[i] && edges[i].src == var).collect();
        out.sort_by_key(|&i| Reverse(name(edges[i].tgt)));

        for i in out {
            if done[i] {
                continue;
            }
            done[i] = true;
            let e = &edges[i];
            let spec = CSpec::new(e.spec)?;

            if bound.contains(&e.tgt) {
                steps.push(Step::Out { edge: e.id, src: e.src, tgt: e.tgt, spec, bind: false, tests: Vec::new() });
            } else {
                bound.push(e.tgt);
                steps.push(Step::Out { edge: e.id, src: e.src, tgt: e.tgt, spec, bind: true, tests: take_tests(e.tgt) });
                visit(e.tgt, edges, done, bound, steps, take_tests, name)?;
            }
        }
        Ok(())
    }

    // Edges out of nodes already bound by the enclosing pattern come first.
    for &var in known {
        visit(var, &edges, &mut done, &mut bound, &mut steps, &mut take_tests, &name)?;
    }

    loop {
        let next = roots.iter().copied().find(|v| !bound.contains(v));

        // An edge into a bound node from an unbound one (only in a `without`): bind its source backwards.
        let backwards = (0..edges.len()).find(|&i| !done[i] && bound.contains(&edges[i].tgt) && !bound.contains(&edges[i].src));
        if next.is_none()
            && let Some(i) = backwards
        {
            done[i] = true;
            let e = &edges[i];
            bound.push(e.src);
            steps.push(Step::In { edge: e.id, src: e.src, tgt: e.tgt, spec: CSpec::new(e.spec)?, tests: take_tests(e.src) });
            visit(e.src, &edges, &mut done, &mut bound, &mut steps, &mut take_tests, &name)?;
            continue;
        }

        let next = next.or_else(|| pending.iter().copied().find(|v| !bound.contains(v)));
        let Some(var) = next else { break };
        bound.push(var);
        steps.push(Step::Node { var, tests: take_tests(var) });
        visit(var, &edges, &mut done, &mut bound, &mut steps, &mut take_tests, &name)?;
    }

    // Each check goes right after the step that binds the last node or edge it uses.
    for check in checks {
        let at = check_position(&check, &steps);
        steps.insert(at, Step::Check(check));
    }
    Ok(steps)
}

fn check_position(check: &Check, steps: &[Step]) -> usize {
    let binds = |step: &Step, node: Option<usize>, edge: Option<usize>| match step {
        Step::Node { var, .. } => node == Some(*var),
        Step::Out { edge: e, tgt, bind, .. } => (*bind && node == Some(*tgt)) || (edge.is_some() && *e == edge),
        Step::In { edge: e, src, .. } => node == Some(*src) || (edge.is_some() && *e == edge),
        Step::Check(_) => false,
    };
    let after = |node: Option<usize>, edge: Option<usize>| {
        steps.iter().rposition(|s| binds(s, node, edge)).map_or(0, |p| p + 1)
    };
    let of_ref = |r: &CRef| match r {
        CRef::Node(n, _) => after(Some(*n), None),
        CRef::Edge(e, _) => after(None, Some(*e)),
    };

    match check {
        Check::Node(var, _) => after(Some(*var), None),
        Check::Order(l, _, r) => after(Some(*l), None).max(after(Some(*r), None)),
        Check::Compare(l, _, COperand::Ref(r)) => of_ref(l).max(of_ref(r)),
        Check::Compare(l, _, COperand::Value(_)) => of_ref(l),
    }
}

fn command(cmd: &Command, vars: &mut Vars) -> Result<Cmd, String> {
    let node = |vars: &Vars, name: &str| vars.nodes.get(name).copied().ok_or(format!("unknown node `{name}`"));
    let edge = |vars: &Vars, name: &str| vars.edges.get(name).copied().ok_or(format!("unknown edge `{name}`"));

    Ok(match cmd {
        Command::DelEdge(e) => Cmd::DelEdge(edge(vars, e)?),
        Command::AddEdge { id, src, tgt, label } => {
            let label = match label {
                AddLabel::Unset => LabelExpr::Unset,
                AddLabel::Atomic(text) => LabelExpr::Fixed(Label::parse(text)),
                AddLabel::Feats(feats) => {
                    LabelExpr::Feats(feats.iter().map(|(n, o)| Ok((n.clone(), vars.operand(o)?))).collect::<Result<_, String>>()?)
                }
            };
            let (src, tgt) = (node(vars, src)?, node(vars, tgt)?);
            Cmd::AddEdge { edge: id.as_deref().map(|e| vars.edge(e)), src, tgt, label }
        }
        Command::DelNode(n) => Cmd::DelNode(node(vars, n)?),
        Command::AddNode { id, anchor } => {
            let (anchor, before) = anchor.as_ref().ok_or("unsupported: add_node without a position")?;
            let anchor = node(vars, anchor)?;
            Cmd::AddNode { var: vars.node(id), anchor, before: *before }
        }
        Command::SetFeat { target, value } => {
            let value = vars.operand(value)?;
            if matches!(value, COperand::Value(CValue::Regex(_))) {
                return Err("a regex is not a value".into());
            }
            match vars.feat_ref(target)? {
                CRef::Node(n, f) => Cmd::SetNode(n, f, value),
                CRef::Edge(e, f) => Cmd::SetEdge(e, f, value),
            }
        }
        Command::DelFeat(target) => match vars.feat_ref(target)? {
            CRef::Node(n, f) => Cmd::DelNodeFeat(n, f),
            CRef::Edge(e, f) => Cmd::DelEdgeFeat(e, f),
        },
        Command::Shift { kind, src, tgt, filter } => Cmd::Shift {
            kind: *kind,
            src: node(vars, src)?,
            tgt: node(vars, tgt)?,
            spec: filter.as_ref().map(CSpec::new).transpose()?,
        },
        Command::AppendFeats { src, tgt, filter } => {
            let filter = match filter {
                None => None,
                Some(Value::Regex(r)) => Some(str_regex(r)?),
                Some(Value::Text(_)) => return Err("unsupported: append_feats filter without re\"...\"".into()),
            };
            Cmd::Append { src: node(vars, src)?, tgt: node(vars, tgt)?, filter }
        }
    })
}

// ---------------------------------------------------------------------------------------------
// Matching

#[derive(Clone)]
struct Binding {
    nodes: Vec<usize>,
    /// Per node variable, false for an anonymous `*`: it may share its node with any other.
    named: Arc<[bool]>,
    /// Source, target and current label of each bound edge.
    edges: Vec<Option<(usize, usize, Label)>>,
}

impl Binding {
    /// Whether binding `var` to node `id` would make two named variables share a node.
    fn taken(&self, var: usize, id: usize) -> bool {
        self.named[var] && self.nodes.iter().zip(self.named.iter()).any(|(&n, &named)| named && n == id)
    }
}

fn node_of(graph: &Graph, id: usize) -> &Node {
    graph.nodes[id].as_ref().expect("bound nodes exist")
}

/// Enumerate matches of `steps` in Grew's order; stop when `found` returns true. Return whether stopped.
fn search(graph: &Graph, steps: &[Step], b: &mut Binding, found: &mut dyn FnMut(&Binding) -> bool) -> bool {
    let Some((step, rest)) = steps.split_first() else { return found(b) };

    match step {
        Step::Check(check) => holds(check, graph, b) && search(graph, rest, b, found),
        Step::Node { var, tests } => {
            for id in (0..graph.nodes.len()).rev() {
                let Some(node) = &graph.nodes[id] else { continue };
                if b.taken(*var, id) || !node_holds(node, tests) {
                    continue;
                }
                b.nodes[*var] = id;
                if search(graph, rest, b, found) {
                    return true;
                }
            }
            b.nodes[*var] = UNBOUND;
            false
        }
        Step::Out { edge, src, tgt, spec, bind, tests } => {
            let s = b.nodes[*src];
            let out = &node_of(graph, s).out;
            let mut order: Vec<usize> = (0..out.len()).rev().collect();
            order.sort_by_key(|&i| Reverse(out[i].0));

            for i in order {
                let (t, label) = &out[i];
                if !spec.matches(label) {
                    continue;
                }
                if *bind {
                    if b.taken(*tgt, *t) || !node_holds(node_of(graph, *t), tests) {
                        continue;
                    }
                    b.nodes[*tgt] = *t;
                } else if b.nodes[*tgt] != *t {
                    continue;
                }
                if let Some(e) = edge {
                    b.edges[*e] = Some((s, *t, label.clone()));
                }
                if search(graph, rest, b, found) {
                    return true;
                }
                if !bind && edge.is_none() {
                    break;
                }
            }
            if *bind {
                b.nodes[*tgt] = UNBOUND;
            }
            if let Some(e) = edge {
                b.edges[*e] = None;
            }
            false
        }
        Step::In { edge, src, tgt, spec, tests } => {
            let t = b.nodes[*tgt];
            for id in (0..graph.nodes.len()).rev() {
                let Some(node) = &graph.nodes[id] else { continue };
                if b.taken(*src, id) || !node_holds(node, tests) {
                    continue;
                }
                for (target, label) in node.out.iter().rev() {
                    if *target != t || !spec.matches(label) {
                        continue;
                    }
                    b.nodes[*src] = id;
                    if let Some(e) = edge {
                        b.edges[*e] = Some((id, t, label.clone()));
                    }
                    if search(graph, rest, b, found) {
                        return true;
                    }
                }
            }
            b.nodes[*src] = UNBOUND;
            if let Some(e) = edge {
                b.edges[*e] = None;
            }
            false
        }
    }
}

/// The value of a node feature, or of an edge's label feature (`label`: the whole label).
fn read(r: &CRef, graph: &Graph, b: &Binding) -> Option<String> {
    match r {
        CRef::Node(n, f) => node_of(graph, b.nodes[*n]).get(f).map(str::to_string),
        CRef::Edge(e, f) => {
            let (_, _, label) = b.edges[*e].as_ref()?;
            if f == "label" { Some(label.to_string()) } else { label.get(f).map(str::to_string) }
        }
    }
}

fn holds(check: &Check, graph: &Graph, b: &Binding) -> bool {
    match check {
        Check::Node(var, tests) => node_holds(node_of(graph, b.nodes[*var]), tests),
        Check::Order(l, op, r) => {
            let (l, r) = (graph.rank[b.nodes[*l]], graph.rank[b.nodes[*r]]);
            match op {
                OrderOp::Next => l > 0 && r == l + 1,
                OrderOp::Prev => r > 0 && l == r + 1,
                OrderOp::Before => l < r,
                OrderOp::After => l > r,
                OrderOp::Crosses => unreachable!("rejected when compiling"),
            }
        }
        Check::Compare(left, op, right) => {
            let Some(left) = read(left, graph, b) else { return false };
            match right {
                COperand::Value(CValue::Regex(re)) => re.is_match(&left) == (*op == CmpOp::Eq),
                COperand::Value(CValue::Text(t)) => compare(&left, *op, t, false),
                COperand::Ref(r) => read(r, graph, b).is_some_and(|right| compare(&left, *op, &right, true)),
            }
        }
    }
}

/// Compare two values as Grew does.
///
/// `features`: both values are features, so `=` and `<>` are numeric when both values are numbers,
/// through the difference (`Inf` against `Inf` is neither equal nor different). Against a literal
/// they compare text. Orderings are numeric.
fn compare(left: &str, op: CmpOp, right: &str, features: bool) -> bool {
    let numbers = ocaml_float(left).zip(ocaml_float(right));
    let ordering = match (op, numbers) {
        (CmpOp::Eq | CmpOp::Ne, _) if !features => Some(left.cmp(right)),
        (_, Some((l, r))) if features => (l - r).partial_cmp(&0.0),
        (_, Some((l, r))) => l.partial_cmp(&r),
        (CmpOp::Eq | CmpOp::Ne, None) => Some(left.cmp(right)),
        // shortcut: Grew stops with an error on a non-numeric ordering; no official rule has one.
        (_, None) => return false,
    };
    let Some(ordering) = ordering else { return false };
    match op {
        CmpOp::Eq => ordering.is_eq(),
        CmpOp::Ne => ordering.is_ne(),
        CmpOp::Lt => ordering.is_lt(),
        CmpOp::Gt => ordering.is_gt(),
        CmpOp::Le => ordering.is_le(),
        CmpOp::Ge => ordering.is_ge(),
    }
}

/// Read a number as OCaml's `float_of_string` does: `_` separators, hex floats, `nan(...)`.
fn ocaml_float(text: &str) -> Option<f64> {
    let text = text.replace('_', "");
    let (sign, body) = match text.as_bytes().first() {
        Some(b'-') => (-1.0, &text[1..]),
        Some(b'+') => (1.0, &text[1..]),
        _ => (1.0, &text[..]),
    };

    if body.len() > 2 && body.get(..2).is_some_and(|p| p.eq_ignore_ascii_case("0x")) {
        let (mantissa, exponent) = match body[2..].find(['p', 'P']) {
            Some(p) => (&body[2..2 + p], body[3 + p..].parse::<i32>().ok()?),
            None => (&body[2..], 0),
        };
        let (int, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        if int.is_empty() && frac.is_empty() {
            return None;
        }

        let mut value = 0.0;
        for c in int.chars().chain(frac.chars()) {
            value = value * 16.0 + c.to_digit(16)? as f64;
        }
        return Some(sign * value * 2f64.powi(exponent - 4 * frac.len() as i32));
    }

    if body.get(..4).is_some_and(|p| p.eq_ignore_ascii_case("nan(")) && body.ends_with(')') {
        return Some(f64::NAN);
    }
    if body.starts_with(['+', '-']) {
        return None;
    }
    body.parse::<f64>().ok().map(|v| sign * v)
}

// ---------------------------------------------------------------------------------------------
// Commands

fn value(operand: &COperand, graph: &Graph, b: &Binding) -> Result<String, String> {
    match operand {
        COperand::Value(CValue::Text(t)) => Ok(t.clone()),
        COperand::Value(CValue::Regex(_)) => unreachable!("rejected when compiling"),
        COperand::Ref(r) => read(r, graph, b).ok_or_else(|| "a command reads a missing feature".to_string()),
    }
}

/// Add an edge unless the same one exists.
fn insert_edge(graph: &mut Graph, src: usize, tgt: usize, label: Label) {
    let out = &mut graph.nodes[src].as_mut().expect("bound nodes exist").out;
    if !out.iter().any(|(t, l)| *t == tgt && *l == label) {
        out.push((tgt, label));
    }
}

fn remove_edge(graph: &mut Graph, src: usize, tgt: usize, label: &Label) {
    if let Some(node) = graph.nodes[src].as_mut()
        && let Some(i) = node.out.iter().position(|(t, l)| *t == tgt && l == label)
    {
        node.out.remove(i);
    }
}

/// Replace the label of a bound edge in place (or add the edge if it was only declared).
fn relabel(graph: &mut Graph, b: &mut Binding, e: usize, change: impl FnOnce(&mut Label)) -> Result<(), String> {
    let (src, tgt, old) = b.edges[e].clone().ok_or("unbound edge")?;
    let mut new = old.clone();
    change(&mut new);
    new.normalize();

    let out = &mut graph.nodes[src].as_mut().ok_or("deleted node")?.out;
    let duplicate = out.iter().any(|(t, l)| *t == tgt && *l == new);
    match out.iter().position(|(t, l)| *t == tgt && *l == old) {
        Some(i) if duplicate && new != old => {
            out.remove(i);
        }
        Some(i) => out[i].1 = new.clone(),
        // `add_edge f: A -> B` declares the edge; it exists once its label is set.
        None if old.0.is_empty() && !duplicate => out.push((tgt, new.clone())),
        None => {}
    }
    b.edges[e] = Some((src, tgt, new));
    Ok(())
}

fn node_mut(graph: &mut Graph, id: usize) -> &mut Node {
    graph.nodes[id].as_mut().expect("bound nodes exist")
}

fn set_feat(node: &mut Node, name: &str, value: String) {
    match node.feats.iter_mut().find(|(n, _)| n == name) {
        Some(f) => f.1 = value,
        None => node.feats.push((name.to_string(), value)),
    }
}

fn execute(cmd: &Cmd, graph: &mut Graph, b: &mut Binding) -> Result<(), String> {
    match cmd {
        Cmd::DelEdge(e) => {
            if let Some((src, tgt, label)) = b.edges[*e].clone() {
                remove_edge(graph, src, tgt, &label);
            }
        }
        Cmd::AddEdge { edge, src, tgt, label } => {
            let (src, tgt) = (b.nodes[*src], b.nodes[*tgt]);
            let label = match label {
                LabelExpr::Unset => None,
                LabelExpr::Fixed(l) => Some(l.clone()),
                LabelExpr::Feats(feats) => {
                    let mut l = Label(feats.iter().map(|(n, o)| Ok((n.clone(), value(o, graph, b)?))).collect::<Result<_, String>>()?);
                    l.normalize();
                    Some(l)
                }
            };
            if let Some(l) = &label {
                insert_edge(graph, src, tgt, l.clone());
            }
            if let Some(e) = edge {
                b.edges[*e] = Some((src, tgt, label.unwrap_or_default()));
            }
        }
        Cmd::DelNode(n) => graph.del_node(b.nodes[*n]),
        Cmd::AddNode { var, anchor, before } => b.nodes[*var] = graph.add_node(b.nodes[*anchor], *before),
        Cmd::SetNode(n, f, o) => {
            let v = value(o, graph, b)?;
            set_feat(node_mut(graph, b.nodes[*n]), f, v);
        }
        Cmd::DelNodeFeat(n, f) => node_mut(graph, b.nodes[*n]).feats.retain(|(name, _)| name != f),
        Cmd::SetEdge(e, f, o) => {
            if f == "label" {
                let new = match o {
                    COperand::Ref(CRef::Edge(other, l)) if l == "label" => {
                        b.edges[*other].as_ref().map(|(_, _, label)| label.clone()).ok_or("unbound edge")?
                    }
                    _ => Label::parse(&value(o, graph, b)?),
                };
                relabel(graph, b, *e, |l| *l = new)?;
            } else {
                let v = value(o, graph, b)?;
                relabel(graph, b, *e, |l| match l.0.iter_mut().find(|(n, _)| n == f) {
                    Some(feat) => feat.1 = v,
                    None => l.0.push((f.clone(), v)),
                })?;
            }
        }
        Cmd::DelEdgeFeat(e, f) => relabel(graph, b, *e, |l| l.0.retain(|(n, _)| n != f))?,
        Cmd::Shift { kind, src, tgt, spec } => {
            let (a, to) = (b.nodes[*src], b.nodes[*tgt]);
            let moves = |label: &Label| spec.as_ref().is_none_or(|s| s.matches(label));

            if matches!(kind, ShiftKind::In | ShiftKind::Both) {
                for id in 0..graph.nodes.len() {
                    if id == to || id == a {
                        continue;
                    }
                    let Some(node) = graph.nodes[id].as_mut() else { continue };
                    let moved: Vec<Label> = node.out.iter().filter(|(t, l)| *t == a && moves(l)).map(|(_, l)| l.clone()).collect();
                    node.out.retain(|(t, l)| !(*t == a && moves(l)));
                    for label in moved {
                        insert_edge(graph, id, to, label);
                    }
                }
            }
            if matches!(kind, ShiftKind::Out | ShiftKind::Both) {
                let node = node_mut(graph, a);
                let moved: Vec<(usize, Label)> =
                    node.out.iter().filter(|(t, l)| *t != to && *t != a && moves(l)).cloned().collect();
                node.out.retain(|(t, l)| !(*t != to && *t != a && moves(l)));
                for (t, label) in moved {
                    insert_edge(graph, to, t, label);
                }
            }
        }
        Cmd::Append { src, tgt, filter } => {
            let feats: Vec<(String, String)> = node_of(graph, b.nodes[*src])
                .feats
                .iter()
                .filter(|(n, _)| !CORE.contains(&n.as_str()))
                .filter(|(n, _)| filter.as_ref().is_none_or(|re| re.is_match(n.strip_prefix(MISC_PREFIX).unwrap_or(n))))
                .cloned()
                .collect();
            let target = node_mut(graph, b.nodes[*tgt]);
            for (name, v) in feats {
                let joined = target.get(&name).map_or(v.clone(), |old| format!("{old}{v}"));
                set_feat(target, &name, joined);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_compare_like_grew() {
        assert!(compare("Inf", CmpOp::Eq, "Inf", false));
        assert!(!compare("Inf", CmpOp::Eq, "Inf", true));
        assert!(!compare("Inf", CmpOp::Ne, "Inf", true));
        assert!(compare("1.0", CmpOp::Eq, "1", true));
        assert!(compare("Fin", CmpOp::Eq, "Fin", true));
        assert!(compare("Inf", CmpOp::Ne, "x", true));

        let equal = [("1_000", "1000"), ("_1", "1"), ("1_", "1"), ("0x1p4", "16"), ("0x.8", "0.5"), ("+5", "5"),
            ("5.", "5"), (".5", "0.5"), ("0X10", "16"), ("1e+2", "100"), ("1E2", "100"), ("0x1_0", "16"),
            ("1__0", "10"), ("-0", "0"), ("0x1P4", "16"), ("1.5e-1", "0.15"), ("-0x10", "-16")];
        for (l, r) in equal {
            assert!(compare(l, CmpOp::Eq, r, true), "{l} = {r}");
        }
        for (l, r) in [("0b101", "5"), ("0o7", "7"), ("0x", "0"), ("1e", "1")] {
            assert!(compare(l, CmpOp::Ne, r, true), "{l} <> {r}");
        }
        for v in ["INF", "infinity", "NaN", "nan(1)"] {
            assert!(!compare(v, CmpOp::Eq, v, true) && !compare(v, CmpOp::Ne, v, true), "{v}");
        }

        assert!(!compare("1_000", CmpOp::Eq, "1000", false));
        assert!(compare("5.0", CmpOp::Ne, "5", false));
        assert!(compare("9", CmpOp::Lt, "10", false));
        assert!(compare("é", CmpOp::Ne, "”", true));
    }
}
