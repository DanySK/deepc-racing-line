#!/usr/bin/env python

import sys
sys.path.append("DeePC/source")
sys.path.append("source")
from source.learning_engine import Abstract_Learning

if __name__ == "__main__":

    obj = Abstract_Learning("YasMarina")
    obj.run_simulation()
    obj.visualize_results()
    exit(0)
