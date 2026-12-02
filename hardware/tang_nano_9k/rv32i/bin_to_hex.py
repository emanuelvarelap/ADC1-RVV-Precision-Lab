import sys
from pathlib import Path

ROM_WORDS = 256
NOP = 0x00000013


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: bin_to_hex.py INPUT.bin OUTPUT.hex")

    binary_path = Path(sys.argv[1])
    hex_path = Path(sys.argv[2])
    image = binary_path.read_bytes()

    if len(image) > ROM_WORDS * 4:
        raise SystemExit(
            f"firmware is {len(image)} bytes; ROM capacity is {ROM_WORDS * 4} bytes"
        )

    image += b"\x13\x00\x00\x00" * ((-len(image)) % 4)
    words = [
        int.from_bytes(image[index : index + 4], "little")
        for index in range(0, len(image), 4)
    ]
    words.extend([NOP] * (ROM_WORDS - len(words)))
    hex_path.write_text("".join(f"{word:08x}\n" for word in words), encoding="ascii")


if __name__ == "__main__":
    main()
