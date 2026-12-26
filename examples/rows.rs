//! Times single rows of a dataset, without Python: cargo run --release --example rows FILE DATASET

use std::time::Instant;

use torchhdf5::{Ask, Axis, File, Object, Options, Request};

fn main() -> torchhdf5::Result<()> {
    let mut words = std::env::args().skip(1);
    let (Some(path), Some(name)) = (words.next(), words.next()) else {
        eprintln!("rows FILE DATASET");
        return Ok(());
    };
    let start = Instant::now();
    let file = File::open(&path, Options { cache: false, ..Options::default() })?;
    let Some(Object::Dataset(dataset)) = file.root().get(&name)? else {
        eprintln!("there is no dataset {name}");
        return Ok(());
    };
    println!("open: {:.1} µs", start.elapsed().as_secs_f64() * 1e6);
    let shape = dataset.about.shape().to_vec();
    let ask = Ask { column: 0, dtype: None };
    let row = |number: u64| {
        let mut axes = vec![Axis::Range { start: number, step: 1, count: 1 }];
        axes.extend(shape[1..].iter().map(|&length| Axis::Range { start: 0, step: 1, count: length as usize }));
        axes
    };
    let size = dataset.about.columns[0].size * shape[1..].iter().product::<u64>() as usize;
    let mut out = vec![0; size];
    let (count, mut number) = (20_000, 1u64);
    for title in ["in random order", "one after the other"] {
        let start = Instant::now();
        for i in 0..count {
            number = if title == "in random order" { (number * 48271) % 2_147_483_647 } else { i };
            dataset.load_into(&mut out, &[Request::new(row(number % shape[0]))], ask, Some(1))?;
        }
        println!("rows {title}: {:.2} µs each", start.elapsed().as_secs_f64() * 1e6 / count as f64);
    }
    Ok(())
}
