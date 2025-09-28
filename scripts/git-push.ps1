# scripts/git-push.ps1
param(
  [Parameter(ValueFromRemainingArguments = $true)]
  [string[]] $Message
)

$ErrorActionPreference = "Stop"

if ($Message.Count -gt 0) {
  $msg = ($Message -join " ")
} else {
  $msg = Read-Host "Commit message"
}

$branch = git rev-parse --abbrev-ref HEAD
$remote = ""
try {
  $remote = git remote get-url origin
} catch {
  $remote = "no-remote"
}

Write-Host "Branch: $branch"
Write-Host "Remote: $remote"

git add -A
try {
  git commit -m "$msg"
} catch {
  Write-Host "Nada que commitear"
}

# Verificar si la rama existe en remoto
$exists = git rev-parse --symbolic-full-name --verify -q "refs/remotes/origin/$branch" 2>$null
if ($LASTEXITCODE -eq 0) {
  git push
} else {
  git push -u origin "$branch"
}