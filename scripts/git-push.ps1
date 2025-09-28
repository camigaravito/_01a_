# scripts/git-push.ps1
param(
  [Parameter(ValueFromRemainingArguments = $true)]
  [string[]] $Message
)

$ErrorActionPreference = "Stop"

# 1) Configurar aquí tu remoto (HTTPS o SSH)
#   Ejemplos:
#   HTTPS: https://github.com/usuario/mi-repo.git
#   SSH:   git@github.com:usuario/mi-repo.git
$REMOTE_URL = "https://github.com/camigaravito/_01a_"  # <- coloca aquí tu URL remota si quieres que el script la gestione

function Set-Remote {
  param([string] $remoteName = "origin", [string] $remoteUrl)

  $hasRemote = $false
  try {
    $null = git remote get-url $remoteName 2>$null
    if ($LASTEXITCODE -eq 0) { $hasRemote = $true }
  } catch {
    $hasRemote = $false
  }

  if ([string]::IsNullOrWhiteSpace($remoteUrl)) {
    # No se proporcionó URL; no tocar remotos
    return $hasRemote
  }

  if ($hasRemote) {
    # Actualizar URL existente
    git remote set-url $remoteName $remoteUrl
  } else {
    # Crear remoto origin
    git remote add $remoteName $remoteUrl
  }
  return $true
}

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

# Si definiste REMOTE_URL, asegurar que origin exista y apunte allí
Set-Remote -remoteName "origin" -remoteUrl $REMOTE_URL

Write-Host "Branch: $branch"
Write-Host "Remote: $remote"
if (-not [string]::IsNullOrWhiteSpace($REMOTE_URL)) {
  Write-Host "Remote (desired): $REMOTE_URL"
}

git add -A
try {
  git commit -m "$msg"
} catch {
  Write-Host "Nada que commitear"
}

# Verificar si la rama existe en remoto
git rev-parse --symbolic-full-name --verify -q "refs/remotes/origin/$branch" 2>$null
if ($LASTEXITCODE -eq 0) {
  git push
} else {
  git push -u origin "$branch"
}