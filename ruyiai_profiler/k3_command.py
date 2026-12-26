"""Turn a single K3 Python invocation into argv, without executing shell syntax."""
import re


def _words(line):
    # Only literal shell words are supported. Reject expansions instead of
    # silently changing the program inputs. Preserve quoted spaces and UTF-8.
    words, word = [], []
    quote = None
    started = False
    i = 0
    while i < len(line):
        c = line[i]
        i += 1
        if c == "\\" and quote != "'":
            if i == len(line):
                raise ValueError("命令未写完，请补全反斜杠后的内容。")
            nxt = line[i]
            if nxt == "\n":
                i += 1
                continue
            if quote == '"' and nxt not in '"\\$\x60':
                word.append("\\")
            word.append(nxt)
            i += 1
            started = True
        elif quote and c == quote:
            quote = None
        elif not quote and c in "'\"":
            quote = c
            started = True
        elif not quote and c in " \t":
            if started:
                words.append("".join(word))
                word, started = [], False
        elif c == "\n":
            raise ValueError("请只粘贴一条命令。跨行时在行末加反斜杠。")
        elif quote != "'" and c in "$\x60":
            raise ValueError("请将变量或命令替换成实际值。字面字符请用单引号包裹。")
        elif not quote and c in ";|&<>()":
            raise ValueError("只支持单条 Python 脚本命令，请去掉管道、重定向或其他命令。")
        elif not quote and (c in "*?[{}" or (not started and c in "#~")):
            raise ValueError("请使用实际路径或参数。相对路径从 SSH 主目录开始，字面字符请用引号包裹。")
        else:
            word.append(c)
            started = True
    if quote:
        raise ValueError("引号未闭合，请补齐后再录制。")
    if started:
        words.append("".join(word))
    return words


def parse_command(command):
    if not isinstance(command, str) or not command.strip():
        raise ValueError("请粘贴 K3 上运行的 Python 命令。")
    line = command.replace("\r\n", "\n").strip("\n")
    if len(line) > 32768 or any(not c.isprintable() and c not in "\t\n" for c in line):
        raise ValueError("命令过长或含不可见字符。")
    if re.match(r"""^\s*(?:(?:python(?:3(?:\.13)?)?|py)\s+)?["']?[a-zA-Z]:[\\/]""", line):
        raise ValueError("请使用 K3 上的脚本路径，不能使用 Windows 路径。")
    argv = _words(line)
    if argv and argv[0] in {"python", "python3", "python3.13", "py"}:
        argv.pop(0)
        if argv and argv[0] == "--":
            argv.pop(0)
    elif argv and re.match(r"\w+=", argv[0]):
        raise ValueError("不支持命令前的环境变量，请核对 K3 运行环境。")
    elif argv and re.fullmatch(r"(?:.*/)?python[\d.]*", argv[0]):
        raise ValueError("录制使用 K3 专用 Python 3.13，请确认环境后使用 python 或 python3。")
    if not argv:
        raise ValueError("请在 Python 后填写 K3 上的 .py 脚本路径。")
    script, *arguments = argv
    if script.startswith("-"):
        raise ValueError("仅支持运行 .py 文件，不支持解释器选项、-m 或 -c。")
    if (not script.endswith(".py") or script.rsplit("/", 1)[-1] == ".py" or
            re.match(r"^[a-zA-Z]:", script) or script.startswith("~") or "\\" in script or
            ".." in script.split("/") or script.strip() != script):
        raise ValueError("请使用 K3 上的 .py 文件，填写绝对路径或相对 SSH 主目录的路径。")
    return {"script": script, "arguments": arguments}
