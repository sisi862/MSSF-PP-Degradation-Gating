import sys
sys.dont_write_bytecode = True
from course import main

if __name__ == "__main__":
    raise SystemExit(main(["prepare"] + sys.argv[1:]))
