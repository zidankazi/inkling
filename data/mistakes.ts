// node data/mistakes.ts
// shiki's labels for the snippets in the write-up's "where it's wrong", so the
// page can underline disagreements without loading shiki. writes demo/mistakes.json

import { writeFileSync } from 'node:fs'
import { labelFile } from './label.ts'

const SNIPPETS = [
  {
    name: 'Objective-C',
    lang: 'objective-c',
    code: `#import <Foundation/Foundation.h>
#import "Cart.h"

// a tiny shopping cart
@implementation Cart

- (instancetype)init {
    self = [super init];
    if (self) {
        _items = [NSMutableDictionary dictionary];
    }
    return self;
}

- (void)addItem:(NSString *)sku quantity:(NSInteger)qty {
    NSNumber *current = self.items[sku] ?: @0;
    self.items[sku] = @(current.integerValue + qty);
}

@end`,
  },
  {
    name: 'Erlang',
    lang: 'erlang',
    code: `-module(cart).
-export([new/0, add/3, total/1]).

%% a tiny shopping cart

new() -> #{}.

add(Sku, Qty, Cart) when Qty > 0 ->
    maps:update_with(Sku, fun(N) -> N + Qty end, Qty, Cart);
add(_Sku, _Qty, Cart) ->
    Cart.

total(Cart) ->
    lists:sum(maps:values(Cart)).

price(<<"apple">>) -> 3;
price(_) -> undefined.`,
  },
]

const out = []
for (const s of SNIPPETS) {
  const { labels } = await labelFile(s.code, s.lang)
  out.push({ ...s, shiki: Array.from(labels) })
}
writeFileSync('demo/mistakes.json', JSON.stringify(out, null, 1) + '\n')
console.log(`wrote demo/mistakes.json (${out.length} snippets)`)
