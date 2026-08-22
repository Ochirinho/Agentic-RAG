import re

def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Разбивка по абзацам с добором до size символов и overlap между чанками.
    Границы стараемся ставить по концу предложения, а не посреди слова."""
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks, buf = [], ""
    for p in paragraphs:
        if len(buf) + len(p) + 1 <= size:
            buf = f"{buf}\n{p}".strip()
        else:
            if buf:
                chunks.append(buf)
            # если абзац сам больше size — режем его по предложениям
            if len(p) > size:
                sentences = re.split(r"(?<=[.!?])\s+", p)
                cur = ""
                for s in sentences:
                    if len(cur) + len(s) + 1 <= size:
                        cur = f"{cur} {s}".strip()
                    else:
                        if cur:
                            chunks.append(cur)
                        cur = s
                buf = cur
            else:
                buf = p
    if buf:
        chunks.append(buf)

    # добавляем overlap: хвост предыдущего чанка в начало следующего
    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = chunks[i - 1][-overlap:]
            overlapped.append(f"{tail} {chunks[i]}".strip())
        chunks = overlapped
    return chunks