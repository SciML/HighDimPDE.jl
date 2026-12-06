require "tempfile"
require "yaml"

def selected?(job, context)
  condition = job.fetch("if", "").delete_prefix("${{").delete_suffix("}}").strip
  return true if condition.empty?

  condition.split("||").map do |clause|
    clause.split("&&").map do |comparison|
      match = comparison.strip.match(/\Agithub\.(\w+)\s*(==|!=)\s*'([^']+)'\z/)
      raise "Unsupported job condition: #{comparison.strip}" unless match

      equal = context.fetch(match[1]).casecmp?(match[3])
      match[2] == "==" ? equal : !equal
    end.all?
  end.any?
end

def deployment_key(binding, job, event, ref, sentinel)
  case binding
  when "${{ secrets.DOCUMENTER_KEY }}"
    sentinel
  when "${{ steps.publish-ref.outputs.allowed == 'true' && secrets.DOCUMENTER_KEY || '' }}"
    guard = job.fetch("steps").find { |step| step["id"] == "publish-ref" }
    Tempfile.create do |output|
      env = { "GITHUB_EVENT_NAME" => event, "GITHUB_REF" => ref, "GITHUB_OUTPUT" => output.path }
      system(env, "bash", "-ec", guard.fetch("run"), unsetenv_others: true, exception: true)
      output.read.lines.include?("allowed=true\n") ? sentinel : ""
    end
  else
    binding
  end
end

workflow = YAML.safe_load_file(ARGV.fetch(0, ".github/workflows/Documentation.yml"), aliases: true)
triggers = workflow.fetch("on") { workflow.fetch(true) }
jobs = workflow.fetch("jobs")
sentinel = "sentinel-deployment-key"
errors = []

publisher = jobs.fetch("publish")
queue = publisher.fetch("concurrency", {})
group = queue.fetch("group", "")
if workflow.key?("concurrency") || group.empty? || group.include?("${{") ||
    queue["queue"] != "max" || queue.fetch("cancel-in-progress", false) != false
  errors << "expected one fixed publishing concurrency group with the maximum pending queue"
end

cases = [
  ["draft PR", "pull_request", "refs/pull/1/merge", "", true],
  ["ready PR", "pull_request", "refs/pull/2/merge", "", true],
  ["docs-only PR", "pull_request", "refs/pull/3/merge", "", true],
  ["feature dispatch", "workflow_dispatch", "refs/heads/feature", "", true],
  ["mixed-case branch dispatch", "workflow_dispatch", "refs/heads/Main", "", true],
  ["release-tag dispatch", "workflow_dispatch", "refs/tags/v2.7.1", "", true],
  ["main dispatch", "workflow_dispatch", "refs/heads/main", sentinel, true],
  ["main push", "push", "refs/heads/main", sentinel, true],
  ["release-tag push", "push", "refs/tags/v2.7.1", sentinel, true],
  ["prerelease-tag push", "push", "refs/tags/v2.8.0-rc.1", sentinel, true],
  ["release tag with build metadata", "push", "refs/tags/v2.7.1+docs.1", sentinel, true],
  ["malformed version-tag push", "push", "refs/tags/v2.8.0-preview_note", "", true],
  ["non-release tag push", "push", "refs/tags/snapshot", "", false],
  ["feature push", "push", "refs/heads/feature", "", false],
]

cases.each do |label, event, ref, expected_key, expected_trigger|
  _, ref_group, ref_name = ref.split("/", 3)
  ref_type = ref_group == "tags" ? "tag" : "branch"
  triggered = if event == "push"
    scope = ref_type == "tag" ? "tags" : "branches"
    triggers.fetch(event).fetch(scope).any? { |pattern| File.fnmatch?(pattern, ref_name, File::FNM_PATHNAME) }
  else
    triggers.key?(event) && triggers[event].nil?
  end
  if triggered != expected_trigger
    errors << "#{label}: expected workflow trigger=#{expected_trigger}, got #{triggered}"
    next
  end
  next unless triggered

  context = { "event_name" => event, "ref" => ref, "ref_type" => ref_type }
  builds = jobs.values.select { |job| selected?(job, context) }.flat_map do |job|
    job.fetch("steps").filter_map do |step|
      [job, step] if step.fetch("run", "").include?("docs/make.jl") && selected?(step, context)
    end
  end
  if builds.size != 1
    errors << "#{label}: expected one docs build, got #{builds.size}"
    next
  end

  job, step = builds.first
  steps = job.fetch("steps")
  ruby_setup = steps.index { |candidate| candidate.fetch("uses", "").start_with?("ruby/setup-ruby@") }
  workflow_test = steps.index { |candidate| candidate["run"] == "ruby .github/tests/documentation_workflow.rb" }
  unless ruby_setup && workflow_test && ruby_setup < workflow_test &&
      steps[ruby_setup].dig("with", "ruby-version") && selected?(steps[ruby_setup], context)
    errors << "#{label}: expected Ruby setup before the workflow test"
  end

  env = [workflow, job, step].reduce({}) { |vars, config| vars.merge(config.fetch("env", {})) }
  key = deployment_key(env.fetch("DOCUMENTER_KEY", ""), job, event, ref, sentinel)
  errors << "#{label}: expected key #{expected_key.inspect}, got #{key.inspect}" unless key == expected_key
  if expected_key == sentinel && job != publisher
    errors << "#{label}: expected the shared publishing queue"
  end
  next unless expected_key.empty?

  checkout = job.fetch("steps").find { |candidate| candidate.fetch("uses", "").start_with?("actions/checkout@") }
  unless job.fetch("permissions", workflow["permissions"]) == { "contents" => "read" } &&
      checkout&.dig("with", "persist-credentials") == false
    errors << "#{label}: expected read-only permissions and non-persistent checkout credentials"
  end
end

abort errors.join("\n") unless errors.empty?

puts "PASS: #{cases.size} documentation workflow event cases"
