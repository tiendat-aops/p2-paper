PYTHON ?= python3
.PHONY: all generate verify pdf
all: pdf
generate:
	$(PYTHON) generate.py
verify:
	$(PYTHON) verify_consistency.py
pdf: verify
	tectonic --keep-logs main.tex
	! grep -Ei 'Overfull|undefined|multiply defined|There (was|were).*error|Illegal,' main.log main.blg

.PHONY: acl
acl: pdf
	$(PYTHON) package_acl.py
