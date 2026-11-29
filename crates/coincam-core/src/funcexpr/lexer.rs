//! Tokenizer shared by Simple mode and the (lightweight) shader-expression reader
//! used by the Advanced -> Simple converter.

use super::FuncError;

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Num(f64),
    Ident(String),
    Sym(&'static str),
    Newline,
    Eof,
}

#[derive(Clone, Debug)]
pub struct Token {
    pub tok: Tok,
    pub line: u32,
    pub col: u32,
}

const SYMS_SIMPLE: &[&str] = &[
    "**", "<=", ">=", "==", "!=", "&&", "||", "+", "-", "*", "/", "%", "^", "(", ")", ",", "?",
    ":", "<", ">", "=", "!", ";",
];

const SYMS_SHADER: &[&str] = &[
    "<<=", ">>=", "**", "<=", ">=", "==", "!=", "&&", "||", "->", "++", "--", "+=", "-=", "*=",
    "/=", "%=", "&=", "|=", "^=", "<<", ">>", "+", "-", "*", "/", "%", "^", "(", ")", ",", "?",
    ":", "<", ">", "=", "!", ";", ".", "{", "}", "[", "]", "&", "|", "~", "@",
];

pub fn describe(t: &Tok) -> String {
    match t {
        Tok::Num(v) => format!("number {v}"),
        Tok::Ident(s) => format!("'{s}'"),
        Tok::Sym(s) => format!("'{s}'"),
        Tok::Newline => "end of line".to_string(),
        Tok::Eof => "end of input".to_string(),
    }
}

/// Tokenize `src`. In `shader` mode, member access / braces / numeric suffixes and
/// preprocessor lines are accepted; `#` starts a comment only in Simple mode.
pub fn lex(src: &str, shader: bool) -> Result<Vec<Token>, FuncError> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut line = 1u32;
    let mut col = 1u32;
    let syms = if shader { SYMS_SHADER } else { SYMS_SIMPLE };

    macro_rules! adv {
        () => {{
            if chars[i] == '\n' {
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
            i += 1;
        }};
    }

    while i < chars.len() {
        let c = chars[i];
        if c == '\n' {
            out.push(Token { tok: Tok::Newline, line, col });
            adv!();
            continue;
        }
        if c.is_whitespace() {
            adv!();
            continue;
        }
        // Comments
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            while i < chars.len() && chars[i] != '\n' {
                adv!();
            }
            continue;
        }
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '*' {
            let (sl, sc) = (line, col);
            adv!();
            adv!();
            let mut closed = false;
            while i < chars.len() {
                if chars[i] == '*' && i + 1 < chars.len() && chars[i + 1] == '/' {
                    adv!();
                    adv!();
                    closed = true;
                    break;
                }
                adv!();
            }
            if !closed {
                return Err(FuncError::new(sl, sc, "unterminated /* comment"));
            }
            continue;
        }
        if c == '#' {
            // Simple: comment. Shader: preprocessor directive line (ignored).
            while i < chars.len() && chars[i] != '\n' {
                adv!();
            }
            continue;
        }
        let (tl, tc) = (line, col);
        // Numbers
        if c.is_ascii_digit() || (c == '.' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit())
        {
            let start = i;
            if shader && c == '0' && i + 1 < chars.len() && (chars[i + 1] == 'x' || chars[i + 1] == 'X')
            {
                adv!();
                adv!();
                let hs = i;
                while i < chars.len() && chars[i].is_ascii_hexdigit() {
                    adv!();
                }
                let s: String = chars[hs..i].iter().collect();
                let v = u64::from_str_radix(&s, 16)
                    .map_err(|_| FuncError::new(tl, tc, "invalid hex literal"))?;
                while i < chars.len() && matches!(chars[i], 'u' | 'i' | 'U') {
                    adv!();
                }
                out.push(Token { tok: Tok::Num(v as f64), line: tl, col: tc });
                continue;
            }
            while i < chars.len() && chars[i].is_ascii_digit() {
                adv!();
            }
            if i < chars.len() && chars[i] == '.' {
                adv!();
                while i < chars.len() && chars[i].is_ascii_digit() {
                    adv!();
                }
            }
            if i < chars.len() && (chars[i] == 'e' || chars[i] == 'E') {
                let save = (i, line, col);
                let mut j = i + 1;
                if j < chars.len() && (chars[j] == '+' || chars[j] == '-') {
                    j += 1;
                }
                if j < chars.len() && chars[j].is_ascii_digit() {
                    while i < j {
                        adv!();
                    }
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        adv!();
                    }
                } else {
                    let _ = save;
                }
            }
            let s: String = chars[start..i].iter().collect();
            let v: f64 = s
                .parse()
                .map_err(|_| FuncError::new(tl, tc, format!("invalid number '{s}'")))?;
            if shader {
                // numeric suffixes: f, h, u, i, lf, LF
                if i + 1 < chars.len()
                    && (chars[i] == 'l' || chars[i] == 'L')
                    && (chars[i + 1] == 'f' || chars[i + 1] == 'F')
                {
                    adv!();
                    adv!();
                } else if i < chars.len() && matches!(chars[i], 'f' | 'F' | 'h' | 'u' | 'U' | 'i')
                {
                    adv!();
                }
            }
            if i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                return Err(FuncError::new(
                    tl,
                    tc,
                    format!(
                        "unexpected '{}' right after number '{s}' (use * for multiplication)",
                        chars[i]
                    ),
                ));
            }
            out.push(Token { tok: Tok::Num(v), line: tl, col: tc });
            continue;
        }
        // Identifiers
        if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                adv!();
            }
            let s: String = chars[start..i].iter().collect();
            out.push(Token { tok: Tok::Ident(s), line: tl, col: tc });
            continue;
        }
        // Symbols (longest match first; lists are ordered by length)
        let mut matched: Option<&'static str> = None;
        for s in syms {
            let sc: Vec<char> = s.chars().collect();
            if i + sc.len() <= chars.len() && chars[i..i + sc.len()] == sc[..] {
                matched = Some(s);
                break;
            }
        }
        match matched {
            Some(s) => {
                for _ in 0..s.chars().count() {
                    adv!();
                }
                out.push(Token { tok: Tok::Sym(s), line: tl, col: tc });
            }
            None => {
                let hint = if c == '.' {
                    " (member access is not available in Simple mode)"
                } else if c == '{' || c == '}' {
                    " (blocks are not available in Simple mode; switch to WGSL/GLSL)"
                } else {
                    ""
                };
                return Err(FuncError::new(tl, tc, format!("unexpected character '{c}'{hint}")));
            }
        }
    }
    out.push(Token { tok: Tok::Eof, line, col });
    Ok(out)
}
