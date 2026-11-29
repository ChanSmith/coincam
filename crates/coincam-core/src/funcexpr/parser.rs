//! Simple-mode parser (precedence climbing) producing a small AST.

use super::lexer::{describe, Tok, Token};
use super::FuncError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
}

impl BinOp {
    pub fn symbol(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Mod => "%",
            BinOp::Pow => "^",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::And => "&&",
            BinOp::Or => "||",
        }
    }
    /// Precedence level (higher binds tighter). Ternary = 0.
    pub fn prec(self) -> u8 {
        match self {
            BinOp::Or => 1,
            BinOp::And => 2,
            BinOp::Eq | BinOp::Ne => 3,
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => 4,
            BinOp::Add | BinOp::Sub => 5,
            BinOp::Mul | BinOp::Div | BinOp::Mod => 6,
            BinOp::Pow => 8,
        }
    }
    pub fn is_compare(self) -> bool {
        matches!(
            self,
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
        )
    }
    pub fn is_logic(self) -> bool {
        matches!(self, BinOp::And | BinOp::Or)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Clone, Debug)]
pub enum ExprKind {
    Num(f64),
    Var(String),
    Unary(UnOp, Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

#[derive(Clone, Debug)]
pub struct Expr {
    pub kind: ExprKind,
    pub line: u32,
    pub col: u32,
}

impl Expr {
    pub fn new(kind: ExprKind, line: u32, col: u32) -> Self {
        Self { kind, line, col }
    }
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Assign {
        name: String,
        expr: Expr,
        line: u32,
        col: u32,
    },
    Expr(Expr),
}

/// Hook used by the shader-expression reader to resolve `a.b` member access.
pub type MemberFn<'a> = &'a dyn Fn(&str, &str, u32, u32) -> Result<Expr, FuncError>;

pub struct Parser<'a> {
    toks: &'a [Token],
    pos: usize,
    depth: u32,
    member: Option<MemberFn<'a>>,
}

impl<'a> Parser<'a> {
    pub fn new(toks: &'a [Token]) -> Self {
        Self { toks, pos: 0, depth: 0, member: None }
    }

    pub fn with_member(toks: &'a [Token], member: MemberFn<'a>) -> Self {
        Self { toks, pos: 0, depth: 0, member: Some(member) }
    }

    fn raw(&self) -> &Token {
        &self.toks[self.pos.min(self.toks.len() - 1)]
    }

    fn skip_nl(&mut self) {
        while matches!(self.raw().tok, Tok::Newline) {
            self.pos += 1;
        }
    }

    /// Next significant token. Newlines are insignificant inside parentheses.
    fn peek(&mut self) -> &Token {
        if self.depth > 0 {
            self.skip_nl();
        }
        self.raw()
    }

    fn bump(&mut self) -> Token {
        let t = self.peek().clone();
        if self.pos < self.toks.len() - 1 {
            self.pos += 1;
        }
        t
    }

    fn is_sym(&mut self, s: &str) -> bool {
        matches!(&self.peek().tok, Tok::Sym(x) if *x == s)
    }

    fn eat_sym(&mut self, s: &str) -> bool {
        if self.is_sym(s) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn err_here(&mut self, msg: impl Into<String>) -> FuncError {
        let t = self.peek().clone();
        FuncError::new(t.line, t.col, msg)
    }

    fn expect_sym(&mut self, s: &str) -> Result<(), FuncError> {
        if self.eat_sym(s) {
            Ok(())
        } else {
            let d = describe(&self.peek().tok.clone());
            Err(self.err_here(format!("expected '{s}', found {d}")))
        }
    }

    pub fn at_eof(&mut self) -> bool {
        self.skip_nl();
        matches!(self.raw().tok, Tok::Eof)
    }

    /// Parse a whole Simple program: `[let] name = expr` statements separated by
    /// newlines or `;`, ending with the result expression (optionally `return expr`).
    pub fn parse_program(&mut self) -> Result<Vec<Stmt>, FuncError> {
        let mut stmts = Vec::new();
        loop {
            while matches!(self.raw().tok, Tok::Newline) || matches!(self.raw().tok, Tok::Sym(";"))
            {
                self.pos += 1;
            }
            if matches!(self.raw().tok, Tok::Eof) {
                break;
            }
            // optional declaration keywords
            if let Tok::Ident(k) = &self.raw().tok {
                if matches!(k.as_str(), "let" | "var" | "const" | "float") {
                    if let Some(Token { tok: Tok::Ident(_), .. }) = self.toks.get(self.pos + 1) {
                        self.pos += 1;
                    }
                }
            }
            let t = self.raw().clone();
            let is_assign = matches!(&t.tok, Tok::Ident(_))
                && matches!(self.toks.get(self.pos + 1).map(|x| &x.tok), Some(Tok::Sym("=")));
            if is_assign {
                let name = if let Tok::Ident(n) = &t.tok { n.clone() } else { unreachable!() };
                self.pos += 2;
                self.skip_nl();
                let expr = self.parse_expr()?;
                stmts.push(Stmt::Assign { name, expr, line: t.line, col: t.col });
            } else {
                if matches!(&t.tok, Tok::Ident(k) if k == "return") {
                    self.pos += 1;
                }
                let e = self.parse_expr()?;
                stmts.push(Stmt::Expr(e));
            }
            match &self.raw().tok {
                Tok::Newline | Tok::Sym(";") | Tok::Eof => {}
                other => {
                    let d = describe(other);
                    let t = self.raw().clone();
                    return Err(FuncError::new(
                        t.line,
                        t.col,
                        format!("unexpected {d}; expected an operator or end of statement"),
                    ));
                }
            }
        }
        Ok(stmts)
    }

    pub fn parse_expr(&mut self) -> Result<Expr, FuncError> {
        let c = self.parse_bin(1)?;
        if self.is_sym("?") {
            let t = self.bump();
            self.depth += 1;
            let a = self.parse_expr()?;
            self.expect_sym(":")?;
            self.depth -= 1;
            self.skip_nl();
            let b = self.parse_expr()?;
            let _ = t;
            let (l, cc) = (c.line, c.col);
            return Ok(Expr::new(
                ExprKind::Ternary(Box::new(c), Box::new(a), Box::new(b)),
                l,
                cc,
            ));
        }
        Ok(c)
    }

    fn bin_op_at(&mut self, lvl: u8) -> Option<BinOp> {
        let t = self.peek();
        let s = match &t.tok {
            Tok::Sym(s) => *s,
            _ => return None,
        };
        let op = match (lvl, s) {
            (1, "||") => BinOp::Or,
            (2, "&&") => BinOp::And,
            (3, "==") => BinOp::Eq,
            (3, "!=") => BinOp::Ne,
            (4, "<") => BinOp::Lt,
            (4, "<=") => BinOp::Le,
            (4, ">") => BinOp::Gt,
            (4, ">=") => BinOp::Ge,
            (5, "+") => BinOp::Add,
            (5, "-") => BinOp::Sub,
            (6, "*") => BinOp::Mul,
            (6, "/") => BinOp::Div,
            (6, "%") => BinOp::Mod,
            _ => return None,
        };
        Some(op)
    }

    fn parse_bin(&mut self, lvl: u8) -> Result<Expr, FuncError> {
        if lvl > 6 {
            return self.parse_unary();
        }
        let mut lhs = self.parse_bin(lvl + 1)?;
        while let Some(op) = self.bin_op_at(lvl) {
            let t = self.bump();
            self.skip_nl();
            let rhs = self.parse_bin(lvl + 1)?;
            lhs = Expr::new(ExprKind::Bin(op, Box::new(lhs), Box::new(rhs)), t.line, t.col);
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, FuncError> {
        self.skip_nl_if_operand();
        let t = self.peek().clone();
        match &t.tok {
            Tok::Sym("-") => {
                self.bump();
                let e = self.parse_unary()?;
                Ok(Expr::new(ExprKind::Unary(UnOp::Neg, Box::new(e)), t.line, t.col))
            }
            Tok::Sym("+") => {
                self.bump();
                self.parse_unary()
            }
            Tok::Sym("!") => {
                self.bump();
                let e = self.parse_unary()?;
                Ok(Expr::new(ExprKind::Unary(UnOp::Not, Box::new(e)), t.line, t.col))
            }
            _ => self.parse_power(),
        }
    }

    fn skip_nl_if_operand(&mut self) {
        // operands may never start with a newline inside an expression; but a newline
        // right after an operator was already skipped. Nothing to do here.
    }

    fn parse_power(&mut self) -> Result<Expr, FuncError> {
        let base = self.parse_primary()?;
        if self.is_sym("^") || self.is_sym("**") {
            let t = self.bump();
            self.skip_nl();
            let exp = self.parse_unary()?;
            return Ok(Expr::new(
                ExprKind::Bin(BinOp::Pow, Box::new(base), Box::new(exp)),
                t.line,
                t.col,
            ));
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> Result<Expr, FuncError> {
        let t = self.peek().clone();
        match &t.tok {
            Tok::Num(v) => {
                self.bump();
                Ok(Expr::new(ExprKind::Num(*v), t.line, t.col))
            }
            Tok::Ident(name) => {
                self.bump();
                if self.is_sym("(") {
                    self.bump();
                    self.depth += 1;
                    let mut args = Vec::new();
                    if !self.is_sym(")") {
                        loop {
                            args.push(self.parse_expr()?);
                            if self.eat_sym(",") {
                                continue;
                            }
                            break;
                        }
                    }
                    self.expect_sym(")")?;
                    self.depth -= 1;
                    return Ok(Expr::new(ExprKind::Call(name.clone(), args), t.line, t.col));
                }
                if let Some(member) = self.member {
                    if self.is_sym(".") {
                        self.bump();
                        let f = self.bump();
                        let field = match &f.tok {
                            Tok::Ident(s) => s.clone(),
                            other => {
                                return Err(FuncError::new(
                                    f.line,
                                    f.col,
                                    format!("expected field name after '.', found {}", describe(other)),
                                ))
                            }
                        };
                        if self.is_sym(".") {
                            return Err(self.err_here("nested member access / swizzles are not supported in Simple mode"));
                        }
                        return member(name, &field, t.line, t.col);
                    }
                    if self.is_sym("[") {
                        return Err(self.err_here("array indexing is not supported in Simple mode"));
                    }
                }
                Ok(Expr::new(ExprKind::Var(name.clone()), t.line, t.col))
            }
            Tok::Sym("(") => {
                self.bump();
                self.depth += 1;
                let e = self.parse_expr()?;
                self.expect_sym(")")?;
                self.depth -= 1;
                Ok(e)
            }
            other => {
                let d = describe(other);
                Err(FuncError::new(t.line, t.col, format!("expected an expression, found {d}")))
            }
        }
    }
}
