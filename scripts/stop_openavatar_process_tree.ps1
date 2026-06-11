param(
    [switch]$IncludeOrphanWorkers,
    [switch]$SkipOrphanWorkers,
    [switch]$ShowGpu
)

$ErrorActionPreference = "SilentlyContinue"

$allPython = Get-CimInstance Win32_Process -Filter "name = 'python.exe'"
$allProcesses = Get-CimInstance Win32_Process
$roots = $allPython | Where-Object {
    $_.CommandLine -like "*OpenAvatarChat-recursive*" -or
    $_.CommandLine -like "*debug_start_demo.py*"
}

$targetIds = New-Object System.Collections.Generic.HashSet[int]
$queue = New-Object System.Collections.Generic.Queue[int]

foreach ($root in $roots) {
    [void]$targetIds.Add([int]$root.ProcessId)
    $queue.Enqueue([int]$root.ProcessId)
}

$listenersBefore = Get-NetTCPConnection -LocalPort 8282,19091 -ErrorAction SilentlyContinue |
    Select-Object LocalAddress,LocalPort,State,OwningProcess
foreach ($listener in $listenersBefore) {
    $ownerId = [int]$listener.OwningProcess
    if ($ownerId -gt 0 -and $targetIds.Add($ownerId)) {
        $queue.Enqueue($ownerId)
    }
}

if ($IncludeOrphanWorkers -or -not $SkipOrphanWorkers) {
    $allProcessIds = @{}
    foreach ($proc in $allProcesses) {
        $allProcessIds[[int]$proc.ProcessId] = $true
    }
    $orphans = $allPython | Where-Object {
        $_.CommandLine -like "*multiprocessing.spawn*" -and
        ($_.CommandLine -like "*multiprocessing-fork*" -or $_.CommandLine -like "*spawn_main*") -and
        $_.ExecutablePath -like "*\AppData\Roaming\uv\python\*" -and
        -not $allProcessIds.ContainsKey([int]$_.ParentProcessId)
    }
    foreach ($orphan in $orphans) {
        $orphanId = [int]$orphan.ProcessId
        if ($targetIds.Add($orphanId)) {
            $queue.Enqueue($orphanId)
        }
    }
}

while ($queue.Count -gt 0) {
    $parentId = $queue.Dequeue()
    $children = $allPython | Where-Object { [int]$_.ParentProcessId -eq $parentId }
    foreach ($child in $children) {
        $childId = [int]$child.ProcessId
        if ($targetIds.Add($childId)) {
            $queue.Enqueue($childId)
        }
    }
}

if ($targetIds.Count -eq 0) {
    Write-Host "No OpenAvatarChat python processes found."
} else {
    $ids = @()
    foreach ($id in $targetIds) {
        $ids += [int]$id
    }
    $ids = $ids | Sort-Object -Descending
    Write-Host "Stopping OpenAvatarChat process tree: $($ids -join ', ')"
    foreach ($id in $ids) {
        Stop-Process -Id $id -Force
    }
}

Start-Sleep -Seconds 3

$listeners = Get-NetTCPConnection -LocalPort 8282,19091 -ErrorAction SilentlyContinue |
    Select-Object LocalAddress,LocalPort,State,OwningProcess
if ($listeners) {
    Write-Host "Remaining listeners:"
    $listeners | Format-Table
} else {
    Write-Host "No listeners on ports 8282 or 19091."
}

if ($ShowGpu) {
    nvidia-smi --query-gpu=memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader
}
