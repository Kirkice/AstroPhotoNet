#!/usr/bin/env python3
"""Static validation for the shader-authoring-agent Skill.

Uses only the Python standard library and does not require Unity or an MCP.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import unquote, urlparse


SKILL_ROOT = Path(__file__).resolve().parents[1]
WEB_DOCUMENT = "references/web-visual-validation.md"
PREVIEW = Path("tools/shader_preview")
PREVIEW_FILES = ("render.py", "compiler.py", "runtime.js", "bindings.js", "capture.mjs",
                 "carriers.js", "inspector.html", "inspector.js", "package.json", "package-lock.json")
GENERIC_PROFILE = "references/profiles/generic-unity.md"
GENERIC_RUNTIME = "profiles/generic-unity.json"

PBR_DOCUMENT = "references/pbr-authoring.md"
GRAPH_DOCUMENT = "references/rendering-semantic-graph.md"
WORKFLOW_DOCUMENTS = {
    "references/project-conventions.md": {
        "ShaderFamily": (
            "familyId domain pipelineContract carrierContract members standardReferences negativeReferences "
            "sharedIncludes lightingContract materialContract passContract keywordContract guiContract "
            "extensionPoints conventions exceptions evidence confidence"
        ),
        "ProjectShaderConvention": (
            "id category scope requirement level evidence source references confidence exceptions conflicts verification"
        ),
        "ProjectConventionResolution": (
            "status knowledgeBaseVersion scopeFingerprint familyId familyEvidence standardReferences "
            "negativeReferences applicableConventions conflicts approvedExceptions verificationPlan sourceRevisions"
        ),
    },
    "references/reference-authoring.md": {
        "ReferenceSet": "structuralBaseline styleReferences featureReferences libraryReferences negativeReferences",
    },
    "references/pass-scheduling.md": {
        "PassSchedule": (
            "scheduleId sourceEvidence draws orderEdges attachments sharedSemantics validationGroups status"
        ),
    },
    "references/procedural-sdf.md": {
        "ProceduralContract": (
            "featureId nodeIds mode domain field filtering intersection surface errorBudget costBudget validationCases"
        ),
    },
    "references/mobile-optimization.md": {
        "MobileOptimizationPlan": (
            "revision targets scenarios passCosts precision bandwidth overdraw variants budgets actions evidence"
        ),
    },
    "references/render-carriers.md": {
        "CarrierContract": "carrierId kind producer drawMode streams transforms variants evidence preview status",
    },
    "references/render-resources.md": {
        "RenderResourceDependency": (
            "resourceId kind producer lifetime consumers format coordinates requirement projectStatus "
            "previewStatus fallback evidence"
        ),
    },
    "references/ui-2d.md": {
        "UI2DContract": "consumer geometry atlas tint clipping states validationCases",
    },
    "references/shader-maintainability.md": {
        "ShaderMaintainability": "styleEvidence contracts commentSites checks",
    },
    GRAPH_DOCUMENT: {
        "RenderingSemanticGraph": (
            "graphId sourceIntentId route domain carriers resourceEdges scheduleId shadingModels workflow nodes edges "
            "effectComposition outputContract unresolvedSemantics debugContract"
        ),
        "GraphNode": (
            "id kind phase stage passRoles condition origin inputs outputs dependsOn reads writes "
            "preconditions requiredCapabilities fallbackBehavior debugChannels validationStage "
            "sourceIntentFields sourceEffectLayerId"
        ),
        "ResolvedSemanticGraph": (
            "graphId status selectedNodes omittedNodes fallbackNodes resolvedRenderState "
            "requiredProjectAnchors unresolvedCapabilities evidence validationPlan"
        ),
    },
    "references/effect-design.md": {
        "EffectDesign": (
            "graphId visualGoals features nodeIds featureId visualPurpose algorithm implementationSource requiredInputs "
            "artistParameters neutralState reads writes compositionOrder integrationStage integrationAnchor "
            "affectedPasses keywordStrategy performanceImpact validationCriteria"
        ),
        "ShaderModificationBoundary": "immutableContracts extensionPoints approvedDeviations forbiddenChanges",
    },
    "references/shader-parity.md": {
        "ReferenceShaderParityManifest": "baselineRevision baselineContracts conventionChecks featureChecks approvedDeviations",
        "BaselineEquivalenceTest": "controls neutralState samples tolerance evidence",
    },
    PBR_DOCUMENT: {
        "MaterialIntent": "identity scope surface",
        "ProjectShaderProfile": "knowledgeBaseVersion taskId",
    },
}
STATE_ENTRY = "RESOLVE_UNITY_BACKEND"
TERMINALS = {"PASS", "BLOCKED", "WAIT_USER", "CLARIFY", "UNSUPPORTED"}


@dataclass
class Finding:
    check: str
    status: str
    message: str
    file: Optional[str] = None
    line: Optional[int] = None


class Validator:
    def __init__(self, root: Path, strict: bool = False) -> None:
        self.root = root.resolve()
        self.strict = strict
        self.findings: list[Finding] = []

    def rel(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except ValueError:
            return str(path)

    def add(
        self,
        check: str,
        status: str,
        message: str,
        path: Optional[Path] = None,
        line: Optional[int] = None,
    ) -> None:
        self.findings.append(
            Finding(check, status, message, self.rel(path) if path else None, line)
        )

    def error(self, check: str, message: str, path: Optional[Path] = None, line: Optional[int] = None) -> None:
        self.add(check, "error", message, path, line)

    def warning(self, check: str, message: str, path: Optional[Path] = None, line: Optional[int] = None) -> None:
        self.add(check, "warning", message, path, line)

    def passed(self, check: str, message: str) -> None:
        self.add(check, "passed", message)

    def read_utf8(self, path: Path, check: str) -> Optional[str]:
        try:
            data = path.read_bytes()
        except OSError as exc:
            self.error(check, f"Cannot read file: {exc}", path)
            return None
        if data.startswith(b"\xef\xbb\xbf"):
            self.error(check, "UTF-8 BOM is not allowed", path, 1)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            self.error(check, f"File is not valid UTF-8: {exc}", path)
            return None
        for number, line in enumerate(text.splitlines(), 1):
            bad = [ch for ch in line if ord(ch) < 32 and ch not in "\t"]
            if bad:
                self.error(check, "Line contains an unexpected control character", path, number)
        return text

    def validate_required_files(self) -> None:
        required = [
            self.root / "SKILL.md",
            *(self.root / name for name in WORKFLOW_DOCUMENTS),
            self.root / "references/unity-execution-backends.md",
            self.root / "references/profiles/profile-schema.md",
            self.root / WEB_DOCUMENT,
            self.root / GENERIC_PROFILE,
            self.root / "references/shader-gui.md",
            self.root / "references/review-workflow.md",
            self.root / "tools/mobile-budget.py",
            *(self.root / PREVIEW / name for name in PREVIEW_FILES),
            self.root / PREVIEW / GENERIC_RUNTIME,
        ]
        missing = [self.rel(path) for path in required if not path.is_file()]
        if missing:
            for path in missing:
                self.error("structure.required-files", f"Required file is missing: {path}")
        else:
            self.passed("structure.required-files", f"Found {len(required)} required files")

    def text_files(self, *suffixes: str) -> Iterable[Path]:
        for parent, directories, files in os.walk(self.root):
            directories[:] = sorted(d for d in directories if d.lower() != "node_modules")
            for name in sorted(files):
                if name.lower().endswith(suffixes):
                    yield Path(parent) / name

    def validate_text_encoding(self) -> None:
        before = len(self.findings)
        count = 0
        for path in self.text_files(".md", ".json", ".py", ".js", ".mjs"):
            self.read_utf8(path, "text.utf8")
            count += 1
        if before == len(self.findings):
            self.passed("text.utf8", f"Validated UTF-8 encoding for {count} text files")

    def validate_frontmatter(self) -> None:
        path = self.root / "SKILL.md"
        text = self.read_utf8(path, "frontmatter")
        if text is None:
            return
        lines = text.splitlines()
        if not lines or lines[0] != "---":
            self.error("frontmatter", "SKILL.md must start with a standalone '---'", path, 1)
            return
        try:
            end = lines.index("---", 1)
        except ValueError:
            self.error("frontmatter", "Frontmatter has no closing standalone '---'", path)
            return
        fields: dict[str, str] = {}
        for number, line in enumerate(lines[1:end], 2):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            match = re.match(r"^([A-Za-z][A-Za-z0-9_-]*):\s*(.*)$", line)
            if not match:
                self.error("frontmatter", "Unsupported or malformed top-level YAML field", path, number)
                continue
            key, value = match.groups()
            if key in fields:
                self.error("frontmatter", f"Duplicate frontmatter key: {key}", path, number)
            fields[key] = value.strip()
        for key in ("name", "description"):
            if not fields.get(key):
                self.error("frontmatter", f"Required frontmatter key is missing or empty: {key}", path)
        if fields.get("name") != self.root.name:
            self.error(
                "frontmatter",
                f"Frontmatter name must equal Skill directory name '{self.root.name}'",
                path,
            )
        if not any(f.check == "frontmatter" and f.status == "error" for f in self.findings):
            self.passed("frontmatter", "SKILL.md frontmatter is valid")

    @staticmethod
    def markdown_links(text: str, include_images: bool = True) -> Iterable[tuple[int, str]]:
        # Images are checked too. Angle brackets and optional Markdown titles are handled.
        pattern = re.compile(r"!?\[[^\]]*\]\((<[^>]+>|[^)\s]+)(?:\s+['\"][^)]*['\"])?\)")
        for number, line in enumerate(text.splitlines(), 1):
            for match in pattern.finditer(line):
                if not include_images and match[0].startswith("!"):
                    continue
                target = match.group(1)
                if target.startswith("<") and target.endswith(">"):
                    target = target[1:-1]
                yield number, target

    def validate_markdown(self) -> None:
        broken = 0
        checked = 0
        for path in self.text_files(".md"):
            text = self.read_utf8(path, "markdown.links")
            if text is None:
                continue
            self.validate_workflow_contract(path, text.replace("\r\n", "\n"))
            for number, target in self.markdown_links(text):
                parsed = urlparse(target)
                if parsed.scheme or target.startswith("#"):
                    continue
                raw_path = unquote(target.split("#", 1)[0])
                if not raw_path:
                    continue
                # A trailing :line suffix is documentation syntax, not part of the path.
                raw_path = re.sub(r":\d+(?::\d+)?$", "", raw_path)
                checked += 1
                candidate = (path.parent / raw_path).resolve()
                try:
                    candidate.relative_to(self.root)
                except ValueError:
                    self.error("markdown.links", f"Relative link escapes Skill root: {target}", path, number)
                    broken += 1
                    continue
                if not candidate.exists():
                    self.error("markdown.links", f"Broken relative link: {target}", path, number)
                    broken += 1
        if broken == 0:
            self.passed("markdown.links", f"Validated {checked} internal Markdown links")
        if not any(f.check.startswith("workflow.") and f.status == "error" for f in self.findings):
            self.passed("workflow.contract", "Workflow definitions, direct links, PBR steps and state transitions are valid")

    @staticmethod
    def fenced_yaml(text: str) -> Optional[str]:
        match = re.search(r"```ya?ml\s*\n(.*?)\n```", text, re.DOTALL | re.IGNORECASE)
        return match.group(1) if match else None

    def validate_profiles(self) -> None:
        before = len(self.findings)
        path = self.root / GENERIC_PROFILE
        text = self.read_utf8(path, "profiles.contract")
        if text is None:
            return
        config = self.fenced_yaml(text.replace("\r\n", "\n"))
        if not config:
            self.error("profiles.contract", "Profile has no fenced YAML block", path)
            return
        expected = {
            "detection": {"fallback: true"},
            "domainCandidates": {"character: []", "scene: []", "vfx: []", "ui: []", "sprite: []", "sharedLibrary: []"},
            "shaderGui": {"mode: preserve_existing", "requiredForNewShaders: false",
                          "requiredForMaterialUpdates: false", "policy: null"},
            "review": {"enabled: false", "policy: null", "codeScopes: []", "protectedScopes: []"},
            "validation": {"backend: webgl2", "runtime: generic-unity"},
        }
        if not re.search(r"^id: generic-unity$", config, re.M) or re.search(r"^generatedShaders:", config, re.M):
            self.error("profiles.contract", "Expected generic-unity without project output rules", path)
        for section, fields in expected.items():
            matches = re.findall(rf"^{section}:[ \t]*\n((?:[ \t]+[^\n]*(?:\n|$))+)", config, re.M)
            if len(matches) != 1 or sorted(line.strip() for line in matches[0].splitlines()) != sorted(fields):
                self.error("profiles.contract", f"Missing or non-generic configuration: {section}", path)
        if before == len(self.findings):
            self.passed("profiles.contract", "Generic Unity profile is project-independent")

    def preview_json(self, name: str) -> dict:
        path = self.root / PREVIEW / name
        text = self.read_utf8(path, "preview.assets")
        if text is None:
            return {}
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            self.error("preview.assets", f"Invalid JSON: {exc}", path, exc.lineno)
            return {}
        if not isinstance(data, dict):
            self.error("preview.assets", "Expected a JSON object", path)
            return {}
        return data

    def validate_preview(self) -> None:
        before = len(self.findings)
        config = self.preview_json(GENERIC_RUNTIME)
        for field in ("uniforms", "textures", "attributes"):
            if not isinstance(config.get(field), dict):
                self.error("preview.assets", f"Expected an object for {field}", self.root / PREVIEW / GENERIC_RUNTIME)
        if config.get("textures"):
            self.error("preview.assets", "Project textures belong in external runtime inputs", self.root / PREVIEW / GENERIC_RUNTIME)
        dependencies = self.preview_json("package.json").get("dependencies")
        packages = self.preview_json("package-lock.json").get("packages")
        if not isinstance(dependencies, dict) or not {"three", "playwright-core"} <= dependencies.keys():
            self.error("preview.assets", "Missing Three.js or Playwright dependency", self.root / PREVIEW / "package.json")
        else:
            for name, version in dependencies.items():
                entry = packages.get(f"node_modules/{name}") if isinstance(packages, dict) else None
                if not isinstance(entry, dict) or not version or entry.get("version") != version:
                    self.error("preview.assets", f"Expected locked {name}@{version}", self.root / PREVIEW / "package-lock.json")
        if before == len(self.findings):
            self.passed("preview.assets", "WebGL2 runtime profiles and locked dependencies are valid")

    def validate_no_legacy_bindings(self) -> None:
        forbidden_paths = [
            "fixed-sphere",
            "AIShaderAuthoring.mat",
            "ValidationFixtureResolution",
            "PREPARE_VALIDATION_FIXTURE",
            "CAPTURE_EVIDENCE",
            "Packages/com.ai.shader-authoring/Tests",
            "Tests/Test.mat",
            "../../../../Tests/",
        ]
        fixed_tool_names = [
            "get_editor_state",
            "execute_editor_command",
            "get_asset_revision",
            "inspect_shader_structure",
            "write_generated_text_asset",
            "refresh_and_compile_assets",
            "get_unity_job",
            "get_console_diagnostics",
            "capture_validation",
            "ensure_validation_scene",
            "export_compiled_gles_variants",
        ]
        errors = 0
        for path in self.text_files(".md", ".json"):
            text = self.read_utf8(path, "portability.legacy-bindings")
            if text is None:
                continue
            for number, line in enumerate(text.splitlines(), 1):
                for token in forbidden_paths:
                    if token in line:
                        self.error("portability.fixed-path", f"Legacy fixed fixture path is forbidden: {token}", path, number)
                        errors += 1
                for token in fixed_tool_names:
                    if re.search(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", line):
                        self.error("portability.fixed-tool", f"Workflow is bound to a legacy tool name: {token}", path, number)
                        errors += 1
        if errors == 0:
            self.passed("portability.legacy-bindings", "No legacy fixed paths or MCP tool bindings found")

    def validate_workflow_contract(self, path: Path, text: str) -> None:
        name = self.rel(path)
        steps = []
        in_fence = False
        for number, line in enumerate(text.splitlines(), 1):
            if line.startswith("```"):
                in_fence = not in_fence
            elif not in_fence:
                heading = re.match(r"^#{1,6}\s+Step\s+([2-5])\b", line, re.IGNORECASE)
                if heading:
                    steps.append(heading[1])
                    if name != PBR_DOCUMENT:
                        self.error("workflow.pbr", f"Step {heading[1]} belongs only in {PBR_DOCUMENT}", path, number)
        if name == PBR_DOCUMENT and steps != ["2", "3", "4", "5"]:
            self.error("workflow.pbr", "Expected Step 2–5 headings exactly once, in order", path)

        if name == "SKILL.md":
            self.validate_state_machine(path, text)
            self.validate_definitions(path, text, {
                "ShaderCodePlan": "maintainability carriers resources ui2d passSchedule proceduralFeatures mobilePlan"
            })
            prose = re.sub(r"^```.*?^```[ \t]*$", "", text, flags=re.MULTILINE | re.DOTALL)
            linked = set()
            for _, target in self.markdown_links(prose, include_images=False):
                parsed = urlparse(target)
                if not parsed.scheme and not parsed.netloc:
                    linked.add((path.parent / unquote(parsed.path)).resolve())
            for document in (*WORKFLOW_DOCUMENTS, WEB_DOCUMENT):
                if (self.root / document).resolve() not in linked:
                    self.error("workflow.links", f"Missing direct Markdown link to {document}", path)
        elif name in WORKFLOW_DOCUMENTS:
            self.validate_definitions(path, text, WORKFLOW_DOCUMENTS[name])
            if name in (PBR_DOCUMENT, "references/reference-authoring.md", "references/effect-design.md"):
                links = {target for _, target in self.markdown_links(text, include_images=False)}
                if Path(GRAPH_DOCUMENT).name not in links:
                    self.error("workflow.graph", "Missing shared rendering graph link", path)
                for contract in WORKFLOW_DOCUMENTS[GRAPH_DOCUMENT]:
                    if re.search(rf"^{contract}[ \t]*$", text, re.MULTILINE):
                        self.error("workflow.graph", f"{contract} must be defined only in {GRAPH_DOCUMENT}", path)
        elif name == "references/unity-execution-backends.md":
            if "BACKEND_CAPABILITY_UNAVAILABLE" not in text:
                self.error("workflow.contract", "Missing BACKEND_CAPABILITY_UNAVAILABLE", path)
        elif name == WEB_DOCUMENT:
            normalized = text.lower()
            for token in ("WebGL2", "Three.js", "GLSL", "render.py"):
                if token.lower() not in normalized:
                    self.error("workflow.contract", f"Web preview protocol is missing {token}", path)

    def validate_definitions(self, path: Path, text: str, contracts: dict[str, str]) -> None:
        # Only indented fields under a standalone contract name count, never prose or use sites.
        blocks = re.findall(r"^```text[ \t]*\n(.*?)^```[ \t]*$", text, re.MULTILINE | re.DOTALL)
        for contract, required in contracts.items():
            pattern = rf"^{contract}[ \t]*\n((?:[ \t]+[^\n]*(?:\n|$))+)"
            bodies = [body for block in blocks for body in re.findall(pattern, block, re.MULTILINE)]
            if len(bodies) != 1:
                self.error("workflow.contract", f"Expected one definition of {contract}, found {len(bodies)}", path)
                continue
            fields = []
            for line in bodies[0].splitlines():
                fields.extend(re.findall(r"(?:^|[,，])\s*(\w+)(?:\[\])?", re.split(r"[:：]", line, 1)[0]))
            missing = sorted(set(required.split()) - set(fields))
            if missing:
                self.error("workflow.contract", f"{contract} missing fields: {', '.join(missing)}", path)
            if contract == "ShaderCodePlan" and "maintainability" not in missing:
                bindings = re.findall(r"^  maintainability:[ \t]*(.*)$", bodies[0], re.MULTILINE)
                if bindings != ["ShaderMaintainability"]:
                    self.error("workflow.contract", "Expected one maintainability: ShaderMaintainability binding", path)
            if contract == "ReferenceSet" and (
                fields.count("structuralBaseline") != 1 or re.search(r"\bstructuralBaseline\s*\[", bodies[0])
            ):
                self.error("workflow.contract", "ReferenceSet requires exactly one scalar structuralBaseline", path)

    def validate_state_machine(self, path: Path, text: str) -> None:
        check = "workflow.states"
        machine = re.search(r"^##[ \t]+状态机\s+```text[ \t]*\n(.*?)^```[ \t]*$", text, re.MULTILINE | re.DOTALL)
        if not machine:
            self.error(check, "Missing state machine text block under ## 状态机", path)
            return
        first = text.count("\n", 0, machine.start(1)) + 1
        lines = machine[1].splitlines()
        graph: dict[str, list[str]] = {}
        locations: dict[str, int] = {}
        identifier = r"[A-Z][A-Z0-9_]*"
        for index in range(0, len(lines), 2):
            state = lines[index].strip()
            number = first + index
            if not re.fullmatch(identifier, state) or state in TERMINALS or state in locations:
                self.error(check, f"Invalid, terminal or duplicate state declaration: {state}", path, number)
                continue
            locations[state] = number
            if index + 1 == len(lines) or not lines[index + 1].strip().startswith("->"):
                self.error(check, f"Missing transition line for {state}", path, number)
                continue
            targets = [part.strip() for part in lines[index + 1].strip()[2:].split("|")]
            if not all(re.fullmatch(identifier, target) for target in targets):
                self.error(check, f"Malformed transition for {state}", path, number + 1)
                continue
            graph[state] = targets

        # Both routes must pass through the shared graph before a plan is possible.
        gates = {
            "VERIFY_REFERENCE": "BUILD_GRAPH",
            "NORMALIZE_INTENT": "BUILD_GRAPH",
            "BUILD_GRAPH": "ANALYZE_PROJECT",
            "ANALYZE_PROJECT": "RESOLVE_CAPABILITIES",
            "RESOLVE_CAPABILITIES": "DESIGN_EFFECTS",
        }
        for state, successor in gates.items():
            next_states = set(graph.get(state, [])) - {"BLOCKED", "CLARIFY", "WAIT_USER"}
            if next_states != {successor}:
                self.error(check, f"{state} must proceed through {successor}", path, locations.get(state, first))
        for required in (STATE_ENTRY, "RESOLVE_PROJECT_PROFILE"):
            if required not in locations:
                self.error(check, f"Missing required state: {required}", path, first)
        for state, targets in graph.items():
            for target in targets:
                if target not in locations and target not in TERMINALS:
                    self.error(check, f"Undefined state: {state} -> {target}", path, locations[state] + 1)

        reachable = set()
        pending = [STATE_ENTRY]
        while pending:
            state = pending.pop()
            if state not in reachable:
                reachable.add(state)
                pending.extend(graph.get(state, []))
        for state, number in locations.items():
            if state not in reachable:
                self.error(check, f"Unreachable state: {state}", path, number)
        if "PASS" not in reachable:
            self.error(check, f"PASS is unreachable from {STATE_ENTRY}", path, first)

    def run(self) -> list[Finding]:
        self.validate_required_files()
        self.validate_text_encoding()
        self.validate_frontmatter()
        self.validate_markdown()
        self.validate_profiles()
        self.validate_preview()
        self.validate_no_legacy_bindings()
        return self.findings


def render_text(root: Path, findings: list[Finding], strict: bool) -> None:
    for finding in findings:
        if finding.status == "passed":
            print(f"PASS  {finding.check}: {finding.message}")
            continue
        location = ""
        if finding.file:
            location = f" [{finding.file}{':' + str(finding.line) if finding.line else ''}]"
        print(f"{finding.status.upper():5} {finding.check}: {finding.message}{location}")
    errors = sum(item.status == "error" for item in findings)
    warnings = sum(item.status == "warning" for item in findings)
    passes = sum(item.status == "passed" for item in findings)
    effective_errors = errors + (warnings if strict else 0)
    print(
        f"\nSkill: {root}\nResult: {'FAILED' if effective_errors else 'PASSED'} "
        f"({passes} passed checks, {errors} errors, {warnings} warnings"
        f"{' treated as errors' if strict and warnings else ''})"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Statically validate shader-authoring-agent")
    parser.add_argument("--root", type=Path, default=SKILL_ROOT, help="Skill root (defaults to script parent)")
    parser.add_argument("--format", choices=("text", "json"), default="text", help="Output format")
    parser.add_argument("--strict", action="store_true", help="Treat warnings as failures")
    args = parser.parse_args()

    root = args.root.resolve()
    validator = Validator(root, args.strict)
    findings = validator.run()
    errors = sum(item.status == "error" for item in findings)
    warnings = sum(item.status == "warning" for item in findings)
    failed = errors > 0 or (args.strict and warnings > 0)

    if args.format == "json":
        print(
            json.dumps(
                {
                    "status": "failed" if failed else "passed",
                    "skillRoot": str(root),
                    "strict": args.strict,
                    "errorCount": errors,
                    "warningCount": warnings,
                    "checks": [asdict(item) for item in findings],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        render_text(root, findings, args.strict)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
