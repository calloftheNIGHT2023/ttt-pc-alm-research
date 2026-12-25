param([string[]]$Names = @('loop-3d_s3'))
$ErrorActionPreference = 'Stop'
$rev = 'd3ad541c9c9d9c7f7cbfa5064a13fc81aebeb9e2'
$root = Join-Path $env:UWB_DIR 'source'
[void][IO.Directory]::CreateDirectory($root)
$tree = Invoke-RestMethod -Uri "https://api.github.com/repos/utiasASRL/starloc/git/trees/main?recursive=1" -TimeoutSec 30
if ($tree.sha -ne $rev) { throw 'Wrong source revision' }
foreach($name in $Names){
    if ($name -notmatch '^[a-z0-9-]+_s[1-5]$') {throw 'Invalid trajectory'}
    $item = $tree.tree | Where-Object {$_.path -eq "data/$name/uwb.csv"}
    if (!$item -or $item.size -gt 26000000) {throw 'Unexpected file'}
    $f = Join-Path $root "$name.csv"
    if (!(Test-Path -LiteralPath $f)){
        $tmp = Join-Path $root "$name.csv.part"
        if (Test-Path -LiteralPath $tmp){throw 'Prior partial download'}
        Invoke-WebRequest -UseBasicParsing -Uri "https://raw.githubusercontent.com/utiasASRL/starloc/main/data/$name/uwb.csv" -TimeoutSec 90 -OutFile $tmp
        if ((Get-Item -LiteralPath $tmp).Length -ne $item.size -or (git hash-object --no-filters -- $tmp) -ne $item.sha) { throw "Unverified data $name" }
        [IO.File]::Move($tmp,$f)
    }
    if ((git hash-object --no-filters -- $f) -ne $item.sha) { throw "Wrong blob $name" }
    Write-Output "$name $($item.size) $($item.sha)"
}
