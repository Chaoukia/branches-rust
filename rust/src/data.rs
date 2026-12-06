//! The training data, as packed indicator vectors: one per literal (attribute, value) and one per class.

use std::collections::BTreeSet;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Encoding {
    /// Multiclass classification of ordinally encoded data.
    Ordinal,
    /// Binary classification of binary data.
    Binary,
    /// Multiclass classification of binary data.
    Multi,
}

impl Encoding {
    pub fn parse(s: &str) -> Result<Encoding, String> {
        match s {
            "ordinal" => Ok(Encoding::Ordinal),
            "binary" => Ok(Encoding::Binary),
            "multi" => Ok(Encoding::Multi),
            _ => Err("encoding must be 'ordinal' or 'binary' or 'multi'.".into()),
        }
    }
}

pub struct Data {
    pub encoding: Encoding,
    /// Number of examples.
    pub n_total: usize,
    /// Number of 64-bit words of a bit vector.
    pub words: usize,
    pub n_attributes: usize,
    /// Number of classes K: the classes are 0, ..., K-1.
    pub n_classes: usize,
    /// Number of values of each attribute (2 with the binary encodings).
    pub categories: Vec<usize>,
    /// Bit of the literal (attribute, 0) in the identifiers; the literal (attribute, value) has bit offset + value.
    pub offsets: Vec<usize>,
    /// The attribute of each literal bit.
    pub attribute_of_lit: Vec<u16>,
    pub n_lits: usize,
    /// Indicator vectors of the literals, `words` words each.
    lits: Vec<u64>,
    /// Indicator vectors of the classes, `words` words each.
    classes: Vec<u64>,
    /// Indicator vector of all the examples.
    pub full: Vec<u64>,
}

impl Data {
    /// `values`: the data matrix, row-major, `n_rows` x `n_cols`, the last column being the class.
    pub fn new(values: &[i64], n_rows: usize, n_cols: usize, encoding: Encoding) -> Result<Data, String> {
        if n_cols < 2 {
            return Err("The data must have at least one attribute and the class column.".into());
        }
        if n_rows == 0 {
            return Err("The data must have at least one example.".into());
        }
        if values.len() != n_rows * n_cols {
            return Err("The data does not have the given shape.".into());
        }
        let q = n_cols - 1;
        if q >= u16::MAX as usize {
            return Err("Too many attributes.".into());
        }
        let at = |i: usize, j: usize| values[i * n_cols + j];
        let words = n_rows.div_ceil(64);

        // Classes.
        let mut y_max = 0i64;
        for i in 0..n_rows {
            let y = at(i, q);
            if y < 0 {
                return Err("The classes must be non-negative integers.".into());
            }
            y_max = y_max.max(y);
        }
        // With the binary encoding, the classes are 0 and non-zero (the latter predicted as 1).
        let n_classes = if encoding == Encoding::Binary { 2 } else { y_max as usize + 1 };
        if n_classes > 256 {
            return Err("At most 256 classes are supported.".into());
        }
        let mut classes = vec![0u64; n_classes * words];
        for i in 0..n_rows {
            let y = at(i, q);
            let k = if encoding == Encoding::Binary { (y != 0) as usize } else { y as usize };
            classes[k * words + (i >> 6)] |= 1u64 << (i & 63);
        }

        // Literals.
        let categories: Vec<usize> = match encoding {
            Encoding::Ordinal => (0..q).map(|j| (0..n_rows).map(|i| at(i, j)).collect::<BTreeSet<_>>().len()).collect(),
            _ => vec![2; q],
        };
        if encoding == Encoding::Ordinal && categories.iter().any(|&c| c > 64) {
            return Err("At most 64 categories per attribute are supported.".into());
        }
        let mut offsets = Vec::with_capacity(q);
        let mut n_lits = 0;
        for &c in &categories {
            offsets.push(n_lits);
            n_lits += c;
        }
        let mut attribute_of_lit = Vec::with_capacity(n_lits);
        for (j, &c) in categories.iter().enumerate() {
            attribute_of_lit.extend(std::iter::repeat_n(j as u16, c));
        }
        let mut lits = vec![0u64; n_lits * words];
        for j in 0..q {
            for i in 0..n_rows {
                let v = at(i, j);
                let lit = match encoding {
                    // As the Python implementation: value 1 is the right child, any other value the left one.
                    Encoding::Binary | Encoding::Multi => Some(offsets[j] + (v == 1) as usize),
                    // Category v of an attribute with c categories; values outside 0..c belong to no child.
                    Encoding::Ordinal => (v >= 0 && (v as usize) < categories[j]).then(|| offsets[j] + v as usize),
                };
                if let Some(l) = lit {
                    lits[l * words + (i >> 6)] |= 1u64 << (i & 63);
                }
            }
        }
        let mut full = vec![u64::MAX; words];
        if n_rows % 64 != 0 {
            full[words - 1] = (1u64 << (n_rows % 64)) - 1;
        }
        Ok(Data {
            encoding,
            n_total: n_rows,
            words,
            n_attributes: q,
            n_classes,
            categories,
            offsets,
            attribute_of_lit,
            n_lits,
            lits,
            classes,
            full,
        })
    }

    /// Indicator vector of the literal of bit `l`.
    #[inline(always)]
    pub fn lit(&self, l: usize) -> &[u64] {
        &self.lits[l * self.words..(l + 1) * self.words]
    }

    /// Indicator vector of class `k`.
    #[inline(always)]
    pub fn class(&self, k: usize) -> &[u64] {
        &self.classes[k * self.words..(k + 1) * self.words]
    }

    /// Number of 64-bit words of the identifiers.
    pub fn id_words(&self) -> usize {
        self.n_lits.div_ceil(64).max(1)
    }
}
