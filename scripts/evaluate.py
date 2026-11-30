import sys
sys.dont_write_bytecode = True
from course import main

if __name__ == "__main__":
    raise SystemExit(main(["evaluate"] + sys.argv[1:]))
