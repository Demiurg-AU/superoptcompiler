use egg::{
    rewrite as rw, AstSize, Extractor,
    RecExpr, Rewrite, Runner, SymbolLang, CostFunction, Id,
};
use std::time::Duration;

fn rules() -> Vec<Rewrite<SymbolLang, ()>> {
    vec![
        rw!("add-zero"; "(+ ?a 0)" => "?a"),
        rw!("sub-zero"; "(- ?a 0)" => "?a"),
        rw!("sub-self"; "(- ?a ?a)" => "0"),
        rw!("mul-one"; "(* ?a 1)" => "?a"),
        rw!("mul-zero"; "(* ?a 0)" => "0"),
        rw!("xor-zero"; "(^ ?a 0)" => "?a"),
        rw!("xor-self"; "(^ ?a ?a)" => "0"),
        rw!("and-self"; "(& ?a ?a)" => "?a"),
        rw!("or-self"; "(| ?a ?a)" => "?a"),
        rw!("and-zero"; "(& ?a 0)" => "0"),
        rw!("or-zero"; "(| ?a 0)" => "?a"),

        rw!("add-comm"; "(+ ?a ?b)" => "(+ ?b ?a)"),
        rw!("mul-comm"; "(* ?a ?b)" => "(* ?b ?a)"),
        rw!("xor-comm"; "(^ ?a ?b)" => "(^ ?b ?a)"),
        rw!("and-comm"; "(& ?a ?b)" => "(& ?b ?a)"),
        rw!("or-comm"; "(| ?a ?b)" => "(| ?b ?a)"),

        rw!("add-assoc";
            "(+ (+ ?a ?b) ?c)" =>
            "(+ ?a (+ ?b ?c))"),

        rw!("mul-assoc";
            "(* (* ?a ?b) ?c)" =>
            "(* ?a (* ?b ?c))"),

        rw!("factor-add";
            "(+ (* ?a ?b) (* ?a ?c))" =>
            "(* ?a (+ ?b ?c))"),

        rw!("factor-sub";
            "(- (* ?a ?b) (* ?a ?c))" =>
            "(* ?a (- ?b ?c))"),

        rw!("distribute";
            "(* ?a (+ ?b ?c))" =>
            "(+ (* ?a ?b) (* ?a ?c))"),

        rw!("absorption-and";
            "(& ?a (| ?a ?b))" => "?a"),

        rw!("absorption-or";
            "(| ?a (& ?a ?b))" => "?a"),

        rw!("xor-cancel";
            "(^ (^ ?a ?b) ?b)" => "?a"),

        rw!("bit-distribute";
            "(& ?a (| ?b ?c))" =>
            "(| (& ?a ?b) (& ?a ?c))"),

        rw!("bit-factor";
            "(| (& ?a ?b) (& ?a ?c))" =>
            "(& ?a (| ?b ?c))"),

        rw!("double-add";
            "(+ ?a ?a)" => "(* ?a 2)"),

rw!("cancel-add-sub";
            "(- (+ ?a ?b) ?b)" => "?a"),

        // Modular Boolean-Arithmetic (MBA) identities (valid mod 2^w for all BV widths)
        rw!("mba-xor-and2-to-add";
            "(+ (^ ?a ?b) (* 2 (& ?a ?b)))" => "(+ ?a ?b)"),
        rw!("mba-xor-and2-comm-to-add";
            "(+ (^ ?a ?b) (* (& ?a ?b) 2))" => "(+ ?a ?b)"),
        rw!("mba-and2-xor-to-add";
            "(+ (* 2 (& ?a ?b)) (^ ?a ?b))" => "(+ ?a ?b)"),
        rw!("mba-or-and-to-add";
            "(+ (| ?a ?b) (& ?a ?b))" => "(+ ?a ?b)"),
        rw!("mba-and-or-to-add";
            "(+ (& ?a ?b) (| ?a ?b))" => "(+ ?a ?b)"),
        rw!("mba-or-sub-and-to-xor";
            "(- (| ?a ?b) (& ?a ?b))" => "(^ ?a ?b)"),
        rw!("mba-or-sub-xor-to-and";
            "(- (| ?a ?b) (^ ?a ?b))" => "(& ?a ?b)"),
        rw!("mba-add-sub-and2-to-xor";
            "(- (+ ?a ?b) (* 2 (& ?a ?b)))" => "(^ ?a ?b)"),
        rw!("mba-add-sub-and2-comm-to-xor";
            "(- (+ ?a ?b) (* (& ?a ?b) 2))" => "(^ ?a ?b)"),
        rw!("mba-xor-or-to-and";
            "(^ (^ ?a ?b) (| ?a ?b))" => "(& ?a ?b)"),
        rw!("mba-or-xor-to-and";
            "(^ (| ?a ?b) (^ ?a ?b))" => "(& ?a ?b)"),
        rw!("mba-xor-and-to-or";
            "(^ (^ ?a ?b) (& ?a ?b))" => "(| ?a ?b)"),
        rw!("mba-add-to-or-and";
            "(+ ?a ?b)" => "(+ (| ?a ?b) (& ?a ?b))"),
    ]
}

// Alternative extraction from the same saturated graph, not repeated saturation.
struct MachineCost { mode: u8 }
impl CostFunction<SymbolLang> for MachineCost {
    type Cost = (usize, usize);
    fn cost<C>(&mut self, enode: &SymbolLang, mut costs: C) -> Self::Cost
    where C: FnMut(Id) -> Self::Cost {
        let weight = if enode.children.is_empty() { 0 }
                     else if enode.op.to_string() == "*" { 3 } else { 1 };
        let (mut depth, mut work) = (0usize, 0usize);
        for child in &enode.children {
            let (a,b) = costs(*child);
            let (d,w) = if self.mode == 0 { (a,b) } else { (b,a) };
            depth = depth.max(d);
            work = work.saturating_add(w);
        }
        depth = depth.saturating_add(weight);
        work = work.saturating_add(weight);
        if self.mode == 0 { (depth,work) } else { (work,depth) }
    }
}

fn main() {
    let input = std::env::args()
        .nth(1)
        .expect("Expression required");

    let expression: RecExpr<SymbolLang> =
        input.parse().expect("Invalid expression");

    let runner = Runner::<SymbolLang, ()>::default()
        .with_expr(&expression)
        .with_iter_limit(20)
        .with_node_limit(25000)
        .with_time_limit(Duration::from_secs(3))
        .run(&rules());


    if std::env::args().any(|arg| arg == "--dump-egraph-json") {
        let root_id = runner.egraph.find(runner.roots[0]);
        let mut class_strs = Vec::new();
        for class in runner.egraph.classes() {
            let cid = usize::from(class.id);
            let mut node_strs = Vec::new();
            for (idx, node) in class.nodes.iter().enumerate() {
                let op_escaped = node.op.to_string().replace('\\', "\\\\").replace('"', "\\\"");
                let children: Vec<String> = node.children.iter().map(|c| format!("\"e{}\"", usize::from(runner.egraph.find(*c)))).collect();
                node_strs.push(format!(
                    "{{\"node_id\":\"e{}_n{}\",\"eclass_id\":\"e{}\",\"op\":\"{}\",\"children_eclasses\":[{}]}}",
                    cid, idx, cid, op_escaped, children.join(",")
                ));
            }
            class_strs.push(format!("[{}]", node_strs.join(",")));
        }
        let all_nodes: Vec<String> = class_strs.into_iter().map(|s| s.trim_start_matches('[').trim_end_matches(']').to_string()).filter(|s| !s.is_empty()).collect();
        println!("{{\"root_eclass\":\"e{}\",\"enodes\":[{}]}}", usize::from(root_id), all_nodes.join(","));
        return;
    }

    let extractor =
        Extractor::new(&runner.egraph, AstSize);

    let (cost, best) =
        extractor.find_best(runner.roots[0]);

    eprintln!(
        "AST_SIZE={} EGRAPH_NODES={} STOP={:?}",
        cost,
        runner.egraph.total_size(),
        runner.stop_reason
    );

    println!("{}", best);
    if std::env::args().any(|arg| arg == "--alternatives") {
        for mode in 0..2 {
            let (_, alternative) = Extractor::new(&runner.egraph, MachineCost { mode })
                .find_best(runner.roots[0]);
            println!("{}", alternative);
        }
    }
}
