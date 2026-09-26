"""Validate package-local analytical scripts without rewriting DolphinDB syntax.

This deliberately supports SQL, CTEs and local analytical assignments. Dynamic
code, arbitrary function calls and writes to persisted table handles are excluded.
"""
import re
from dataclasses import dataclass


class DolphinDBRejected(ValueError):
    pass


@dataclass
class Token:
    kind: str
    text: str
    start: int
    end: int


PURE_FUNCTIONS = set("""
abs aj avg bar ceil ceiling cj coalesce corr count covar covarp cummax cummin
cumprod cumsum cumcount deltas dense_rank distinct double ej eqNull exp ffill
first floor hour iif int isnull isvalid last lag lead lj log log10 long max min
minute mod move mavg mavgTopN mcount mmax mmin mstd mstdp msum nanotime nanosecond
nullFill percentile pow power prev quantile rank ratios round row_number schema
second sign sqrt std stdp string sum temporalAdd temporalFormat temporalParse
time timestamp tmavg tmmax tmmin tmsum tmwsumTopN toArray wavg wsum year month day
date datehour take reverse sort size lower upper trim replace strlen substr
cumavg datetime geometricMean linearTimeTrend lowRange mcorr nunique right
rollup rowSum rowSum2 segment weekBegin rowNo aggrTopN contextby twindow
kurtosis skew med dayOfWeek dayOfMonth weekOfYear monthOfYear left concat now table
nullIf cumPositiveStreak
all any notIn in between exists from join by over as with select exec having or
and not if interval window begin bucket firs loadTable case when then else where filter
""".lower().split())
# These templates execute their first argument. Restrict it to a named,
# reviewed analytical built-in rather than permitting arbitrary function values.
HIGHER_ORDER_FUNCTIONS = {'aggrtopn', 'contextby', 'twindow'}
ANALYTICAL_CALLBACKS = set("""
abs avg corr count covar covarp cumavg cummax cummin cumprod cumsum cumcount
deltas distinct first last lag lead max min move mavg mcount mmax mmin mstd
mstdp msum nullFill percentile prev quantile rank ratios round sign sqrt std
stdp sum wavg wsum geometricMean nunique
""".lower().split())
# SQL words above are not calls; accepting their parentheses lets the database
# diagnose unsupported SQL syntax. No dynamic evaluator or I/O function is here.
FORBIDDEN = set("""insert update delete drop alter create truncate grant revoke
undef clear append upsert rename save loadtext loadtextinmemory httpclient rpc
run shell system set def function for while do try catch throw share unshare
use module go submitjob pnodeRun peach each eval parseexpr sql metacode into
dropdatabase droptable savetext saveTable appendTable tableInsert runScript
execSQL sqlDS sqlCol objByName getFunction getSessionMemoryStat login logout
""".lower().split())


def tokenize(source):
    tokens = []
    i = 0
    while i < len(source):
        c = source[i]
        if c.isspace():
            i += 1
            continue
        if source.startswith(('//', '--'), i):
            j = source.find('\n', i)
            i = len(source) if j < 0 else j + 1
            continue
        if source.startswith('/*', i):
            j = source.find('*/', i + 2)
            if j < 0:
                raise DolphinDBRejected('Unterminated comment')
            i = j + 2
            continue
        start = i
        if c in "\"'":
            i += 1
            while i < len(source):
                if source[i] == '\\':
                    i += 2
                elif source[i] == c:
                    if i + 1 < len(source) and source[i + 1] == c:
                        i += 2
                    else:
                        i += 1
                        break
                else:
                    i += 1
            else:
                raise DolphinDBRejected('Unterminated string')
            tokens.append(Token('string', source[start:i], start, i))
        elif c == '`':
            # Backtick literals are values, not identifiers. In particular,
            # security codes such as `000001.SZ may begin with digits.
            # Keep statement/operator delimiters outside the masked literal.
            # A bare backtick is the empty string literal; adjacent backticks
            # may therefore form a vector containing an empty value.
            m = re.match(r'`(?:[A-Za-z_0-9]+(?:\.[A-Za-z_0-9]+)*)?', source[i:])
            i += len(m[0])
            tokens.append(Token('symbol', m[0], start, i))
        else:
            m = re.match(r'[A-Za-z_][A-Za-z_0-9]*', source[i:])
            if m:
                i += len(m[0])
                tokens.append(Token('word', m[0], start, i))
            else:
                i += 1
                tokens.append(Token('punct', c, start, i))
    return tokens


def _validate_analytical_callback(tokens, call_index):
    args, current, depth = [], [], 0
    for token in tokens[call_index + 2:]:
        if token.text == ')' and depth == 0:
            args.append(current)
            break
        if token.text == ',' and depth == 0:
            args.append(current)
            current = []
            continue
        if token.text in ('(', '['):
            depth += 1
        elif token.text in (')', ']'):
            depth -= 1
        current.append(token)
    else:
        raise DolphinDBRejected('Unterminated analytical template call')

    named = [arg[2:] for arg in args if len(arg) >= 2
             and arg[0].kind == 'word' and arg[0].text.lower() == 'func'
             and arg[1].text == '=']
    if named:
        # A positional first argument plus func=... is ambiguous/duplicated.
        if len(named) != 1 or len(args[0]) < 2 or args[0][1].text != '=':
            raise DolphinDBRejected('Ambiguous analytical template callback')
        callback = named[0]
    else:
        callback = args[0]
    if (len(callback) != 1 or callback[0].kind != 'word'
            or callback[0].text.lower() not in ANALYTICAL_CALLBACKS):
        raise DolphinDBRejected('Analytical template requires a verified built-in callback')


def validate_dolphindb_readonly(source, database, tables):
    tokens = tokenize(source)
    if not tokens:
        raise DolphinDBRejected('Empty query')
    # Blanking literal/comment contents preserves positions and line boundaries.
    masked = ['\n' if c == '\n' else ' ' for c in source]
    for t in tokens:
        if t.kind not in {'string', 'symbol'}:
            masked[t.start:t.end] = t.text
    code = ''.join(masked)
    aliases = {tokens[i + 1].text.lower() for i, t in enumerate(tokens[:-1]) if t.text.lower() == 'as' and tokens[i + 1].kind == 'word'}
    for i, t in enumerate(tokens):
        if t.kind != 'word' or t.text.lower() not in FORBIDDEN:
            continue
        following = tokens[i + 1] if i + 1 < len(tokens) else None
        previous = tokens[i - 1] if i else None
        statement_start = previous is None or previous.text == ';'
        if previous and '\n' in source[previous.end:t.start] and previous.text.lower() not in {'select','by','where','and','or',',','(','as','='}:
            statement_start = True
        if not statement_start and t.text.lower() in aliases and (following is None or (following.kind == 'punct' and following.text != '(') or following.text.lower() in {'from','as','asc','desc','limit','offset','where','group','order','over'}):
            continue
        raise DolphinDBRejected('Mutation, dynamic execution or external access is not permitted')
    if any(t.text in '{}' for t in tokens) or '::' in code:
        raise DolphinDBRejected('Dynamic or namespaced scripts are not permitted')
    if re.search(r'\w\s*!\s*\(|[)\]]\s*\(', code):
        raise DolphinDBRejected('Mutating or indirect function calls are not permitted')
    if re.search(r'[)\]]\s*(?:\[[^\]]*\]|\.\w+)\s*=(?!=)', code):
        raise DolphinDBRejected('Cannot assign through an indirect table handle')
    refs = 0
    cte_column_lists = {m[1].lower() for m in re.finditer(r'\b(\w+)\s*\(\s*\w+(?:\s*,\s*\w+)*\s*\)\s+as\s*\(', code, re.I)}
    for i, t in enumerate(tokens):
        if t.kind != 'word' or i + 1 >= len(tokens) or tokens[i + 1].text != '(':
            continue
        name = t.text.lower()
        if name not in PURE_FUNCTIONS and name not in cte_column_lists:
            raise DolphinDBRejected('Unverified analytical function: ' + t.text)
        if name in HIGHER_ORDER_FUNCTIONS:
            _validate_analytical_callback(tokens, i)
        if name != 'loadtable':
            continue
        args = tokens[i + 2:i + 6]
        if len(args) != 4 or args[0].kind != 'string' or args[1].text != ',' or args[2].kind not in {'string','symbol'} or args[3].text != ')':
            raise DolphinDBRejected('loadTable requires literal package and table names')
        path = args[0].text[1:-1]
        table = args[2].text[1:] if args[2].kind == 'symbol' else args[2].text[1:-1]
        if path != 'dfs://' + database or table not in tables:
            raise DolphinDBRejected('loadTable is outside the allowed package tables')
        refs += 1
    if not refs:
        raise DolphinDBRejected('DolphinDB runner requires explicit package loadTable references')
    # Track local materialized tables. Only these may receive derived columns;
    # loadTable handles and their aliases must never be assigned through.
    materialized = set()
    for line_match in re.finditer(r'[^;\n]+', code):
        line = line_match[0]
        m = re.match(r'\s*(\w+)\s*=\s*(?!=)(.*)', line)
        if m:
            name, rhs = m.groups()
            if name.lower() in PURE_FUNCTIONS - {'interval','window','begin'}:
                raise DolphinDBRejected('Cannot replace a built-in function')
            if re.match(r'(?:select\b|(?:aj|lj|ej|cj)\s*\()', rhs, re.I) or rhs.strip() in materialized:
                materialized.add(name)
            else:
                materialized.discard(name)
        m = re.match(r'\s*(\w+)\s*(?:\[[^\]]*\]|\.\w+)\s*=(?!=)', line)
        if m and m[1] not in materialized and not _sql_predicate_target(code, line_match.start() + m.start()):
            raise DolphinDBRejected('Assignment requires a local materialized table')
    # A newline inside an assignment target must not evade the local-table check.
    for m in re.finditer(r'\b\w+\s*(?:\[[^\]]*\]|\.\w+)\s*=(?!=)', code):
        if '\n' in m[0] and not _sql_predicate_target(code, m.start()):
            raise DolphinDBRejected('Multiline assignment targets cannot be verified')
    if not any(t.kind == 'word' and t.text.lower() in {'select','exec'} for t in tokens):
        raise DolphinDBRejected('Script must contain an analytical SELECT or EXEC')
    return source.strip()


def _sql_predicate_target(code, start):
    # A qualified equality after ON/WHERE/etc. is a SQL comparison, even when
    # it starts the next line. A standalone subsequent t.column=... remains a
    # table assignment and must pass the materialization check above.
    return re.search(r'\b(?:on|where|having|when|and|or)\s*\(*\s*$', code[:start], re.I) is not None


def result_rows(result):
    """Unwrap REST result envelopes, retaining table rows and scalar/vector data."""
    if not isinstance(result, list):
        raise ValueError('Invalid DolphinDB result shape')
    while len(result) == 1 and isinstance(result[0], list):
        result = result[0]
    if all(isinstance(row, dict) for row in result):
        return result
    if all(not isinstance(row, (dict, list)) for row in result):
        return [{'value': value} for value in result]
    raise ValueError('Invalid DolphinDB table rows')
