export interface Sample {
  name: string
  lang: string // shiki id, only used for the comparison
  unseen?: boolean
  code: string
}

export const SAMPLES: Sample[] = [
  {
    name: 'TypeScript',
    lang: 'typescript',
    code: `import { readFile } from 'node:fs/promises'

interface Note {
  id: number
  title: string
  tags?: string[]
}

// loads notes and drops the empty ones
export async function loadNotes(path: string): Promise<Note[]> {
  const raw = await readFile(path, 'utf8')
  const notes: Note[] = JSON.parse(raw)
  return notes.filter((n) => n.title.trim().length > 0)
}

const MAX_NOTES = 500
console.log(\`limit is \${MAX_NOTES}\`)
`,
  },
  {
    name: 'Python',
    lang: 'python',
    code: `from dataclasses import dataclass


@dataclass
class Rect:
    w: float
    h: float

    def area(self) -> float:
        """width times height"""
        return self.w * self.h


def biggest(rects: list[Rect]) -> Rect | None:
    if not rects:
        return None
    return max(rects, key=lambda r: r.area())


print(biggest([Rect(2, 3), Rect(4, 1.5)]))  # Rect(w=2, h=3)
`,
  },
  {
    name: 'Rust',
    lang: 'rust',
    code: `use std::collections::HashMap;

/// Counts how often each word shows up.
fn word_counts(text: &str) -> HashMap<&str, usize> {
    let mut counts = HashMap::new();
    for word in text.split_whitespace() {
        *counts.entry(word).or_insert(0) += 1;
    }
    counts
}

fn main() {
    let counts = word_counts("the cat and the hat");
    let mut pairs: Vec<_> = counts.into_iter().collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1));
    println!("{:?}", &pairs[..2]);
}
`,
  },
  {
    name: 'Go',
    lang: 'go',
    code: `package main

import (
	"fmt"
	"net/http"
	"time"
)

type Server struct {
	Addr    string
	Timeout time.Duration
}

func (s *Server) Run() error {
	mux := http.NewServeMux()
	mux.HandleFunc("/ping", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintln(w, "pong")
	})
	srv := &http.Server{Addr: s.Addr, Handler: mux, ReadTimeout: s.Timeout}
	return srv.ListenAndServe()
}

func main() {
	s := Server{Addr: ":8080", Timeout: 5 * time.Second}
	if err := s.Run(); err != nil {
		panic(err)
	}
}
`,
  },
  {
    name: 'HTML',
    lang: 'html',
    code: `<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <title>Reading list</title>
    <link rel="stylesheet" href="/style.css" />
  </head>
  <body>
    <!-- filled in by app.js -->
    <ul id="books" class="list"></ul>
    <button type="button" disabled>Load more</button>
    <script src="/app.js" defer></script>
  </body>
</html>
`,
  },
  {
    name: 'CSS',
    lang: 'css',
    code: `:root {
  --ink: #1d1d1f;
  --paper: #fcfcfc;
}

/* single column, nothing fancy */
main {
  max-width: 36rem;
  margin: 4rem auto;
  color: var(--ink);
  background: var(--paper);
}

a:hover,
a:focus-visible {
  text-decoration: underline 1px;
  text-underline-offset: 3px;
}

@media (max-width: 600px) {
  main { margin: 2rem 1rem; }
}
`,
  },
  {
    name: 'Elixir',
    lang: 'elixir',
    unseen: true,
    code: `defmodule Cart do
  @moduledoc "A tiny shopping cart."

  defstruct items: %{}

  def add(%Cart{items: items} = cart, sku, qty \\\\ 1) do
    %{cart | items: Map.update(items, sku, qty, &(&1 + qty))}
  end

  def total(%Cart{items: items}, prices) do
    items
    |> Enum.map(fn {sku, qty} -> Map.fetch!(prices, sku) * qty end)
    |> Enum.sum()
  end
end

cart = %Cart{} |> Cart.add(:apple, 3) |> Cart.add(:pear)
IO.puts(Cart.total(cart, %{apple: 2, pear: 5}))
`,
  },
  {
    name: 'Zig',
    lang: 'zig',
    unseen: true,
    code: `const std = @import("std");

const Point = struct {
    x: i32,
    y: i32,

    pub fn add(a: Point, b: Point) Point {
        return .{ .x = a.x + b.x, .y = a.y + b.y };
    }
};

pub fn main() !void {
    const stdout = std.io.getStdOut().writer();
    var sum = Point{ .x = 0, .y = 0 };
    for (0..10) |i| {
        // walk diagonally
        sum = sum.add(.{ .x = @intCast(i), .y = 1 });
    }
    try stdout.print("{d}, {d}\\n", .{ sum.x, sum.y });
}
`,
  },
  {
    name: 'Dart',
    lang: 'dart',
    unseen: true,
    code: `import 'dart:async';

/// Emits a countdown, one number per second.
class Countdown {
  final int from;
  const Countdown(this.from);

  Stream<int> start() async* {
    for (var i = from; i >= 0; i--) {
      yield i;
      await Future.delayed(const Duration(seconds: 1));
    }
  }
}

void main() async {
  await for (final n in const Countdown(3).start()) {
    print(n == 0 ? 'go' : '$n...');
  }
}
`,
  },
]
