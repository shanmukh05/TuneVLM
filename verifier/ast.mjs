/** AST validation, REPL normalization, and conservative stem extraction for TuneLM V2. */
import { parse } from 'acorn';
import { simple, full } from 'acorn-walk';

const forbidden = new Set([
  'process', 'globalThis', 'global', 'window', 'document',
  'fetch', 'require', 'eval', 'Function', 'WebSocket', 'XMLHttpRequest', 'samples',
  'import', 'constructor', '__proto__', 'prototype', 'setTimeout', 'setInterval',
  'Reflect', 'Proxy', 'console', 'Buffer', 'Deno', 'Bun',
  'Date', 'performance', 'crypto', 'random',
]);

const allowed = new Set([
  'Program', 'ExpressionStatement', 'VariableDeclaration',
  'VariableDeclarator', 'Identifier', 'Literal', 'CallExpression', 'MemberExpression',
  'ArrayExpression', 'ObjectExpression', 'Property', 'ArrowFunctionExpression',
  'BinaryExpression', 'UnaryExpression', 'ConditionalExpression', 'LogicalExpression',
  'BlockStatement', 'ReturnStatement', 'LabeledStatement', 'TemplateLiteral',
  'TemplateElement', 'SequenceExpression', 'SpreadElement', 'AssignmentPattern', 'RestElement',
]);

const tempoNames = new Set(['setcpm', 'setcps', 'setCpm', 'setCps']);
const source = (code, node) => code.slice(node.start, node.end);
const isTempo = (node) =>
  node.type === 'ExpressionStatement' &&
  node.expression.type === 'CallExpression' &&
  tempoNames.has(node.expression.callee.name);

function blockedName(name) {
  if (forbidden.has(name)) throw new Error(`Blocked capability: ${name}`);
}

function validateMember(node) {
  if (!node.computed) return blockedName(node.property.name);
  const integerIndex = node.property.type === 'Literal' && Number.isInteger(node.property.value);
  if (!integerIndex) throw new Error('Computed access is limited to integer indices');
}

const validators = {
  Identifier: (node) => blockedName(node.name),
  MemberExpression: validateMember,
  Property: (node) => blockedName(String(node.key.value ?? node.key.name)),
  LabeledStatement: (node) => {
    if (node.label.name !== '$' && node.label.name !== '_$') {
      throw new Error('Only $: (and muted _$:) track labels are supported');
    }
  },
  VariableDeclaration: (node) => {
    if (node.kind !== 'const' && node.kind !== 'let') {
      throw new Error('Use const or let declarations');
    }
  },
};

export function parseCode(code) {
  const ast = parse(code, { ecmaVersion: 2022 });
  full(ast, (node) => {
    if (!allowed.has(node.type)) throw new Error(`Unsupported syntax: ${node.type}`);
    validators[node.type]?.(node);
  });
  return ast;
}

function trackStatements(code, ast) {
  const setup = [];
  const tracks = [];
  for (const node of ast.body) {
    if (node.type === 'VariableDeclaration' || isTempo(node)) {
      // Allow modular const/let declarations interleaved between $: tracks (official Strudel REPL style)
      setup.push(source(code, node));
      continue;
    }
    if (node.type !== 'LabeledStatement' || node.body.type !== 'ExpressionStatement') {
      throw new Error('Do not mix $: tracks and unlabelled final patterns');
    }
    if (node.label.name === '_$') continue;
    tracks.push(source(code, node.body.expression));
  }
  if (!tracks.length) throw new Error('All tracks are muted (_$:)');
  const stacked = tracks.length === 1 ? tracks[0] : `stack(${tracks.join(',\n')})`;
  return setup.length ? `${setup.join('\n')}\n${stacked}` : stacked;
}

export function normalize(code) {
  const ast = parseCode(code);
  if (ast.body.some((n) => n.type === 'LabeledStatement')) return trackStatements(code, ast);
  if (ast.body.at(-1)?.type !== 'ExpressionStatement') {
    throw new Error('End the program with a musical pattern expression');
  }
  for (const node of ast.body.slice(0, -1)) {
    if (node.type !== 'VariableDeclaration' && !isTempo(node)) {
      throw new Error('Only const/let and tempo setup may precede the final pattern');
    }
  }
  return code;
}

function resolveVoice(node, declarations, seen = new Set()) {
  if (node.type !== 'Identifier' || !declarations.has(node.name)) return node;
  if (seen.has(node.name)) throw new Error('Circular voice declaration');
  seen.add(node.name);
  return resolveVoice(declarations.get(node.name), declarations, seen);
}

export function methods(ast) {
  const names = new Set();
  simple(ast, {
    CallExpression(node) {
      const callee = node.callee;
      if (callee.type === 'Identifier') names.add(callee.name);
      if (callee.type === 'MemberExpression' && !callee.computed) names.add(callee.property.name);
    },
  });
  return [...names].sort();
}

function scaledSpan(node, span) {
  const method = node.callee.property.name;
  if (!span || !['slow', 'fast'].includes(method)) return span;
  const factor = node.arguments[0];
  if (factor?.type !== 'Literal' || typeof factor.value !== 'number' || factor.value <= 0) {
    return span;
  }
  return method === 'slow' ? span * factor.value : span / factor.value;
}

function arrangementSpan(expression, declarations) {
  const node = resolveVoice(expression, declarations);
  if (node.type !== 'CallExpression') return 0;
  if (node.callee.name === 'arrange') {
    return node.arguments.reduce((sum, arg) => {
      if (arg.type === 'SpreadElement') return sum;
      const duration = arg.type === 'ArrayExpression' ? arg.elements[0] : null;
      if (
        duration?.type !== 'Literal' ||
        typeof duration.value !== 'number' ||
        !Number.isFinite(duration.value) ||
        duration.value <= 0
      ) {
        throw new Error('arrange durations must be positive numeric literals');
      }
      return sum + duration.value;
    }, 0);
  }
  if (node.callee.name === 'stack') {
    return Math.max(0, ...node.arguments.map((arg) => arrangementSpan(arg, declarations)));
  }
  if (node.callee.type !== 'MemberExpression') return 0;
  const span = arrangementSpan(node.callee.object, declarations);
  return scaledSpan(node, span);
}

export function arrangementCycles(code) {
  const ast = parseCode(code);
  const declarations = new Map();
  for (const statement of ast.body.filter((s) => s.type === 'VariableDeclaration')) {
    for (const item of statement.declarations) declarations.set(item.id.name, item.init);
  }
  const span = arrangementSpan(ast.body.at(-1).expression, declarations);
  return Math.ceil(span);
}
