// Key Vault in RBAC mode. Its only secret, "api-keys", is set by the owner with
// scripts/azure/set_api_key.sh (never by Bicep, never committed). Soft delete (7 days)
// without purge protection, so teardown + redeploy works (ADR 0001, amendment 1).

param location string
param name string
param appPrincipalId string

@description('Resource id of the app identity: seeds the role assignment names, so what-if can show them.')
param appIdentityId string
param tags object

var secretsUserRoleId = '4633458b-17de-408a-b874-0445c86b69e6' // gitleaks:allow (public built-in role id)

resource vault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: name
  location: location
  tags: tags
  properties: {
    tenantId: subscription().tenantId
    sku: {
      family: 'A'
      name: 'standard'
    }
    enableRbacAuthorization: true
    enableSoftDelete: true
    softDeleteRetentionInDays: 7
    publicNetworkAccess: 'Enabled'
  }
}

resource appSecrets 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(vault.id, appIdentityId, secretsUserRoleId)
  scope: vault
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', secretsUserRoleId)
    principalId: appPrincipalId
    principalType: 'ServicePrincipal'
  }
}

output name string = vault.name
output uri string = vault.properties.vaultUri
