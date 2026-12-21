"""Headless CLI entrypoint: python -m polycrystal"""

from .generator import PolycrystalGenerator
from .models import PolycrystalConfig


def main() -> None:
    generator = PolycrystalGenerator.from_config(PolycrystalConfig())
    generator.run()


if __name__ == "__main__":
    main()
